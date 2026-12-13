"""A ready-made NLI model (natural language inference): given two sentences it says how likely it is that
they contradict each other, that one follows from the other (entailment), or that they are unrelated (neutral).
We ask in both directions and average, because NLI is not symmetric. Torch and transformers are imported only where used."""

DEFAULT = "cross-encoder/nli-deberta-v3-small"


def load(name: str = DEFAULT):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    names = {int(i): label.lower() for i, label in model.config.id2label.items()}
    missing = {"contradiction", "entailment", "neutral"} - set(names.values())
    if missing:
        raise ValueError(f"{name} has labels {sorted(names.values())}; expected contradiction, entailment, neutral")
    return model, tokenizer, names


def predict(model, tokenizer, names, pairs, batch=32, context=True):
    """pairs: [{a: {text, heading, lead}, b: {...}}]; context=False shows the model the bare sentences only. Returns [{contradiction, entailment, neutral}] averaged over both directions."""
    import torch
    from gegenprobe.reasons import nli_text
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            total = [{"contradiction": 0.0, "entailment": 0.0, "neutral": 0.0} for _ in chunk]
            for first, second in (("a", "b"), ("b", "a")):
                enc = tokenizer([nli_text(p[first], context) for p in chunk], [nli_text(p[second], context) for p in chunk],
                                truncation=True, max_length=128, padding=True, return_tensors="pt")
                probs = model(**{k: v.to(device) for k, v in enc.items()}).logits.softmax(-1).cpu()
                for row, p in enumerate(probs):
                    for index, label in names.items():
                        total[row][label] += float(p[index]) / 2
            out += total
    return out
