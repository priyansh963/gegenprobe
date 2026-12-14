"""Find EVERY disagreement in a patient's letters, without being asked about a topic: the system against a plain RAG.

Both sides return pairs: {"a": quote, "b": quote, "label": one of LABELS}. score() compares them with the differences that were
planted in the letters (data/key).
"""
from gegenprobe import pipeline
from gegenprobe.session import Session

LABELS = ["real conflict", "different context", "different dose or use", "cannot tell"]

PROMPT = """You are given every sentence of ONE patient's letters, each with its file and date.
List every pair of sentences about the same condition, medicine or allergy that do not agree. Label each pair with the FIRST rule
that fits:
  cannot tell            one of the two letters has no date, or one claim is only suspected
  different context      one sentence is about the patient and the other about a relative
  real conflict          one says the patient has it and the other says the patient does not
  different dose or use  both say the patient has or takes it, but the dose or frequency differs
quote_a and quote_b: copy the two sentences exactly, without the file, date or heading. List nothing that agrees."""

SCHEMA = {"type": "object", "properties": {"disagreements": {"type": "array", "items": {"type": "object", "properties": {
    "quote_a": {"type": "string"}, "quote_b": {"type": "string"}, "label": {"type": "string", "enum": LABELS}},
    "required": ["quote_a", "quote_b", "label"]}}}, "required": ["disagreements"]}


def from_llm(llm, patient) -> list[dict]:
    """patient: chat.Patient (all of its sentences go to the model)."""
    out = llm(PROMPT, "\n".join(patient.line(c) for c in patient.sentences), SCHEMA)
    return [{"a": d["quote_a"], "b": d["quote_b"], "label": d["label"]} for d in out.get("disagreements", [])]


def from_system(saved, claims, patient, readers, evidence=None) -> tuple[list[dict], list[dict]]:
    """(every difference it labels, only the verified ones): each topic of the patient, as in the app's conflict overview."""
    session = Session(saved, claims, patient, *readers, evidence=evidence)
    topics = sorted({r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] in ("condition", "medicine")})
    every, verified = [], []
    for concept, allergy in [(t, False) for t in topics] + [(None, True)]:
        if not pipeline.select_pairs(saved, patient, concept, allergy):
            continue
        for r in session.answer_topic(concept, allergy=allergy)["records"]:
            if r["answer"] in LABELS:
                pair = {"a": r["pair"]["a"]["text"], "b": r["pair"]["b"]["text"], "label": r["answer"]}
                every.append(pair)
                if r["check"]["verdict"] == "verified":
                    verified.append(pair)
    return every, verified


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split()).strip(" .\"'")


def sentence_of(quote: str, sentences: list[str]) -> str | None:
    """The letter sentence a quote stands for (the longest one inside it), or None when the letters have no such sentence."""
    q = _norm(quote)
    inside = [s for s in map(_norm, sentences) if s and (s == q or f" {s} " in f" {q} " or q.endswith(f": {s}"))]
    return max(inside, key=len) if inside else None


def score(reported: list[dict], planted: list[dict], sentences: list[str]) -> dict:
    """planted: [{'texts': [a, b], 'label': ...}]. Pairs are matched by their two sentences, so a repeat in another letter
    counts once. false_conflicts: pairs called a real conflict that were not planted as one."""
    seen: dict = {}
    invented = 0
    for pair in reported:
        a, b = sentence_of(pair["a"], sentences), sentence_of(pair["b"], sentences)
        if a is None or b is None:
            invented += 1
            continue
        seen.setdefault(frozenset((a, b)), set()).add(pair["label"])
    gold = {frozenset(map(_norm, p["texts"])): p["label"] for p in planted}
    return {"planted": len(gold), "found": sum(k in seen for k in gold), "right_label": sum(label in seen.get(k, ()) for k, label in gold.items()),
            "false_conflicts": sum("real conflict" in labels and gold.get(k) != "real conflict" for k, labels in seen.items()),
            "other_pairs": sum(k not in gold for k in seen), "invented_quotes": invented}
