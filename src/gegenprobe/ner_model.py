"""Entity tagger: BGE-small with one linear layer that gives a BIO tag per word.
A word that splits into several pieces is tagged on its first piece. Torch is imported only where used."""
from gegenprobe import entities

BASE_MODEL = "BAAI/bge-small-en-v1.5"


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _build(base):
    import torch
    from transformers import AutoModel

    class Tagger(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            self.drop = torch.nn.Dropout(0.1)
            self.out = torch.nn.Linear(self.encoder.config.hidden_size, len(entities.TAGS))

        def forward(self, **batch):
            return self.out(self.drop(self.encoder(**batch).last_hidden_state))

    return Tagger()


def _batch(tokenizer, texts, tags=None):
    """Tokenise words; first piece of each word carries the tag, the rest are -100 (ignored)."""
    import torch
    words = [[w for w, _, _ in entities.tokenize(t)] for t in texts]
    enc = tokenizer(words, is_split_into_words=True, padding=True, truncation=True, max_length=128, return_tensors="pt")
    firsts, labels = [], []
    for i in range(len(texts)):
        seen, first, lab = set(), [], []
        for j, w in enumerate(enc.word_ids(i)):
            if w is None or w in seen:
                lab.append(-100)
            else:
                seen.add(w); first.append((j, w))
                lab.append(entities.TAGS.index(tags[i][w]) if tags else 0)
        firsts.append(first); labels.append(lab)
    return enc, firsts, torch.tensor(labels)


def predict(model, tokenizer, texts, batch=64):
    """List of span lists, one per text."""
    import torch
    model.eval()
    device = next(model.parameters()).device
    result = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            enc, firsts, _ = _batch(tokenizer, chunk)
            pred = model(**{k: v.to(device) for k, v in enc.items()}).argmax(-1).cpu()
            for i, text in enumerate(chunk):
                n = len(entities.tokenize(text))
                tags = ["O"] * n
                for j, w in firsts[i]:
                    tags[w] = entities.TAGS[pred[i, j]]
                result.append(entities.tags_to_spans(text, tags))
    return result


def train(examples, tune, base=BASE_MODEL, epochs=6, lr=5e-5, batch=16, seed=42, log=print):
    """examples/tune: [{text, spans}]. Keeps the epoch with the best entity F1 on tune (ties: later epoch)."""
    import copy, random
    import torch
    from transformers import AutoTokenizer

    random.seed(seed); torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = _build(base).to(_device())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(examples) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    tags = [entities.spans_to_tags(e["text"], e["spans"]) for e in examples]
    best, state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = random.sample(range(len(examples)), len(examples))
        total = 0.0
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc, _, labels = _batch(tokenizer, [examples[i]["text"] for i in idx], [tags[i] for i in idx])
            device = next(model.parameters()).device
            logits = model(**{k: v.to(device) for k, v in enc.items()})
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels.to(device), ignore_index=-100)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item() * len(idx)
        pred = predict(model, tokenizer, [e["text"] for e in tune])
        f1 = entities.score_entities([e["spans"] for e in tune], pred)["ALL"]["f1"]
        history.append({"epoch": epoch, "train_loss": total / len(examples), "tune_f1": f1})
        log(f"epoch {epoch}: loss {total / len(examples):.3f}  tune entity F1 {f1:.3f}")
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
