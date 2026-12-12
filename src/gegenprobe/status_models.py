"""Three ways to read a claim's status, subject and time, behind one interface.

1. rules: the cue-word baseline in claims.py.
2. ready-made: bvanaken/clinical-assertion-negation-bert, which only knows status (PRESENT, ABSENT, POSSIBLE).
3. fine-tuned: BGE-small with three small output heads, trained on the train letters plus the varied phrasing.
Torch and transformers are imported only where used, so the rest of the project runs without them.
"""
import re

from gegenprobe import claims

TASKS = {"status": claims.STATUSES, "subject": claims.SUBJECTS, "time": claims.TIMES}
READY_LABELS = {"PRESENT": "present", "ABSENT": "denied", "POSSIBLE": "suspected"}
READY_MODEL = "bvanaken/clinical-assertion-negation-bert"
BASE_MODEL = "BAAI/bge-small-en-v1.5"


def model_text(example: dict) -> tuple[str, str]:
    """(target, context + sentence). The target says which claim to judge when a sentence holds two."""
    context = " ".join(part for part in (example.get("lead", ""), example.get("heading", "")) if part)
    return example.get("target", ""), (f"{context} | " if context else "") + example["text"]


def ready_made_input(example: dict) -> str:
    """The sentence with the claim wrapped in [entity] marks, the way that model was trained.
    If the claim words are not in the sentence (the letters only store a concept name), the whole sentence is marked."""
    text = example["text"].rstrip(".")
    target = example.get("target", "")
    match = re.search(re.escape(target), text, re.IGNORECASE) if target else None
    marked = (f"{text[:match.start()]}[entity] {match.group(0)} [entity]{text[match.end():]}" if match
              else f"[entity] {text} [entity]")
    context = " ".join(part for part in (example.get("lead", ""), example.get("heading", "")) if part)
    return (f"{context}: " if context else "") + marked + "."


def predict_rules(examples: list[dict]) -> dict[str, list[str]]:
    return {"status": [claims.rule_status(e, True) for e in examples],
            "subject": [claims.rule_subject(e, True) for e in examples],
            "time": [claims.rule_time(e, True) for e in examples]}


def predict_ready_made(examples: list[dict], batch: int = 32) -> dict[str, list[str]]:
    """Status only. Subject and time are not something that model was built for."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, TextClassificationPipeline
    pipe = TextClassificationPipeline(model=AutoModelForSequenceClassification.from_pretrained(READY_MODEL),
                                      tokenizer=AutoTokenizer.from_pretrained(READY_MODEL), truncation=True)
    out = pipe([ready_made_input(e) for e in examples], batch_size=batch)
    return {"status": [READY_LABELS[o["label"]] for o in out]}


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _build_model(base: str):
    import torch
    from transformers import AutoModel

    class MultiHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            size = self.encoder.config.hidden_size
            self.drop = torch.nn.Dropout(0.1)
            self.heads = torch.nn.ModuleDict({t: torch.nn.Linear(size, len(labels)) for t, labels in TASKS.items()})

        def forward(self, **batch):
            first = self.encoder(**batch).last_hidden_state[:, 0]
            return {t: head(self.drop(first)) for t, head in self.heads.items()}

    return MultiHead()


def _encode(tokenizer, examples, max_length=96):
    pairs = [model_text(e) for e in examples]
    return tokenizer([a for a, _ in pairs], [b for _, b in pairs], truncation=True, max_length=max_length,
                     padding=True, return_tensors="pt")


def predict_finetuned(model, tokenizer, examples: list[dict], batch: int = 64) -> dict[str, list[str]]:
    import torch
    device = next(model.parameters()).device
    model.eval()
    out = {t: [] for t in TASKS}
    with torch.no_grad():
        for start in range(0, len(examples), batch):
            logits = model(**{k: v.to(device) for k, v in _encode(tokenizer, examples[start:start + batch]).items()})
            for task, labels in TASKS.items():
                out[task] += [labels[i] for i in logits[task].argmax(-1).tolist()]
    return out


def train(examples, tune_examples, base=BASE_MODEL, epochs=5, lr=5e-5, batch=16, seed=42, log=print):
    """Fine-tune and keep the epoch with the best average macro-F1 on the tune examples (ties go to the later epoch). Returns (model, tokenizer, history)."""
    import copy
    import random

    import torch
    from transformers import AutoTokenizer

    from gegenprobe import metrics

    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = _build_model(base).to(_device())
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(examples) + batch - 1) // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = random.sample(range(len(examples)), len(examples))
        total = 0.0
        for start in range(0, len(order), batch):
            chunk = [examples[i] for i in order[start:start + batch]]
            device = next(model.parameters()).device
            logits = model(**{k: v.to(device) for k, v in _encode(tokenizer, chunk).items()})
            loss = sum(torch.nn.functional.cross_entropy(
                logits[t], torch.tensor([labels.index(e[t]) for e in chunk], device=device)) for t, labels in TASKS.items())
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            total += loss.item() * len(chunk)
        predicted = predict_finetuned(model, tokenizer, tune_examples)
        scores = {t: metrics.classification_report([e[t] for e in tune_examples], predicted[t], labels)["macro_f1"]
                  for t, labels in TASKS.items()}
        average = sum(scores.values()) / len(scores)
        history.append({"epoch": epoch, "train_loss": total / len(examples), **scores, "average": average})
        log(f"epoch {epoch}: loss {total / len(examples):.3f}  tune macro-F1 " +
            "  ".join(f"{t} {v:.3f}" for t, v in scores.items()))
        if average >= best:   # on a tie keep the later epoch: it has trained longer
            best, best_state = average, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, tokenizer, history


def save_finetuned(model, tokenizer, folder="data/models/status_bge", history=None):
    import json
    from pathlib import Path

    import torch
    Path(folder).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f"{folder}/weights.pt")
    tokenizer.save_pretrained(folder)
    Path(f"{folder}/history.json").write_text(json.dumps(history or [], indent=1))


def load_finetuned(folder="data/models/status_bge", base=BASE_MODEL):
    import torch
    from transformers import AutoTokenizer
    model = _build_model(base)
    model.load_state_dict(torch.load(f"{folder}/weights.pt", map_location="cpu"))
    return model.to(_device()), AutoTokenizer.from_pretrained(folder)
