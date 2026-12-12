"""Pair model: BGE-small reads two claims together (each with its date and origin) and gives one of five answers.
One linear layer on the first token. Torch is imported only where used."""
from gegenprobe import metrics, reasons

BASE_MODEL = "BAAI/bge-small-en-v1.5"


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _build(base):
    import torch
    from transformers import AutoModel

    class PairClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            self.drop = torch.nn.Dropout(0.1)
            self.out = torch.nn.Linear(self.encoder.config.hidden_size, len(reasons.CLASSES))

        def forward(self, **batch):
            return self.out(self.drop(self.encoder(**batch).last_hidden_state[:, 0]))

    return PairClassifier()


def _encode(tokenizer, pairs):
    inputs = [reasons.pair_input(p) for p in pairs]
    return tokenizer([a for a, _ in inputs], [b for _, b in inputs], truncation=True, max_length=160,
                     padding=True, return_tensors="pt")


def predict(model, tokenizer, pairs, batch=64):
    import torch
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(pairs), batch):
            logits = model(**{k: v.to(device) for k, v in _encode(tokenizer, pairs[s:s + batch]).items()})
            out += [reasons.CLASSES[i] for i in logits.argmax(-1).tolist()]
    return out


def train(pairs, tune, base=BASE_MODEL, epochs=6, lr=5e-5, batch=16, seed=42, log=print):
    """Keeps the epoch with the best macro-F1 on tune (ties go to the later epoch)."""
    import copy, random
    import torch
    from transformers import AutoTokenizer

    random.seed(seed); torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = _build(base).to(_device())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(pairs) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    best, state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = random.sample(range(len(pairs)), len(pairs))
        total = 0.0
        for s in range(0, len(order), batch):
            chunk = [pairs[i] for i in order[s:s + batch]]
            device = next(model.parameters()).device
            logits = model(**{k: v.to(device) for k, v in _encode(tokenizer, chunk).items()})
            target = torch.tensor([reasons.CLASSES.index(p["label"]) for p in chunk], device=device)
            loss = torch.nn.functional.cross_entropy(logits, target)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item() * len(chunk)
        predicted = predict(model, tokenizer, tune)
        f1 = metrics.classification_report([p["label"] for p in tune], predicted, reasons.CLASSES)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": total / len(pairs), "tune_macro_f1": f1})
        log(f"epoch {epoch}: loss {total / len(pairs):.3f}  tune macro-F1 {f1:.3f}")
        if f1 >= best:
            best, state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, tokenizer, history


def save(model, tokenizer, folder, history=None):
    import json
    from pathlib import Path
    import torch
    Path(folder).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f"{folder}/weights.pt")
    tokenizer.save_pretrained(folder)
    Path(f"{folder}/history.json").write_text(json.dumps(history or [], indent=1))


def load(folder, base=BASE_MODEL):
    import torch
    from transformers import AutoTokenizer
    model = _build(base)
    model.load_state_dict(torch.load(f"{folder}/weights.pt", map_location="cpu"))
    return model.to(_device()), AutoTokenizer.from_pretrained(folder)
