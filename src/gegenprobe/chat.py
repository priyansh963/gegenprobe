"""The chat view (version 2) and the three setups that are compared.

  system    the evidence system alone, as frozen (scripts/eval_chat.py and the version 1 screens)
  rag       a plain RAG: search the patient's sentences, the language model answers from the best k
  checked   the model reads ALL the patient's sentences and answers; checker.py compares the answer with the claim records and
            adds warnings and evidence. This is what the app's chat uses.
  combined  an earlier design, kept because it was measured (runs/three_way_run1.json): the model only translates the question
            into one of the system's operations. It often picked the wrong operation.

Every setup returns a Reply with the same fields, so they can be scored the same way:
  verdict  yes | no | conflicting | not_in_letters | list | refused
  items    concept names the answer is about (for list questions)

The model is passed in as llm(system, user, schema) -> dict, so the tests run without one.
"""
import re
from dataclasses import dataclass, field

from gegenprobe import checker, concepts, history
from gegenprobe.ask import Asker
from gegenprobe.bm25 import BM25
from gegenprobe.fusion import rrf
from gegenprobe.session import Session

VERDICTS = ["yes", "no", "conflicting", "not_in_letters", "list"]
HEADLINE = {"yes": "Yes.", "no": "No.", "conflicting": "The letters disagree.", "not_in_letters": "The letters do not mention this.",
            "list": "Here is what the letters say.", "refused": "I cannot answer this from the letters."}


@dataclass
class Reply:
    verdict: str
    items: list
    text: str
    source: str                                  # verified system | rag (unverified) | fixed message
    understood: str = ""                         # what the question was read as
    facts: list = field(default_factory=list)    # the lines the reply rests on
    wording_rejected: str = ""                   # why the model's wording was thrown away, when it was
    check: object = None                         # checker.Check, for the checked setup


def canon(names) -> list:
    """Concept names, one per concept; an unknown name is kept as written so it still counts as an item."""
    out = []
    for name in names:
        c = concepts.link_dictionary(str(name)) or str(name).lower().strip()
        if c and c not in out:
            out.append(c)
    return out


# ---------------------------------------------------------------- the system's answers as (verdict, items, facts)
def _verdict_of_rows(rows) -> str:
    own = [r for r in rows if r["subject"] == "patient"]
    said = {r["status"] for r in own}
    if "present" in said and "denied" in said:
        return "conflicting"
    if "present" in said or "suspected" in said:
        return "yes"
    return "no" if "denied" in said else "not_in_letters"


def _affirmed(rows) -> list:
    return canon(r["concept"] for r in rows if r["status"] in ("present", "suspected") and r["subject"] == "patient" and r["concept"] != "drug allergy")


def from_history(summary: dict, want: str):
    keys = [k for k, _ in history.SECTIONS if want in ("all", k)]
    if want == "all":
        keys = [k for k in keys if k != "family"]
    entries = [(k, e) for k in keys for e in summary[k]]
    if not entries:
        return "not_in_letters", [], ["No claims of this kind are in the letters."]
    items = canon(e["concept"] for _, e in entries if e["status"] != "denied" and e["concept"] != "drug allergy")
    facts = history.lines_of({k: (summary[k] if k in keys else []) for k, _ in history.SECTIONS})
    return "list", items, facts


def from_answer(ans):
    """An ask.Answer (what the frozen system returns) as (verdict, items, facts)."""
    if ans.history:
        keys = [e for section in ("conditions", "medicines", "allergies") for e in ans.history[section]]
        return "list", canon(e["concept"] for e in keys if e["status"] != "denied" and e["concept"] != "drug allergy"), ans.lines
    if ans.status == "refused":
        first = ans.lines[0] if ans.lines else ""
        if re.search(r"(^|\n)No [^.]* in P\d+'s letters", "\n".join(ans.lines)) and "not sure" not in first:
            return "not_in_letters", [], ans.lines
        return "refused", [], ans.lines
    if ans.plan is not None:
        data = ans.plan_result.data or {}
        if ans.plan.kind == "overview":
            topics = canon(data.get("conflict_topics", []))
            return ("conflicting" if topics else "no"), topics, ans.lines
        if ans.plan.kind == "anchored":
            kept = [r for r in data.get("kept", []) if r["status"] == "present" and r["subject"] == "patient"]
            return ("list", canon(r["concept"] for r in kept), ans.lines) if kept else ("refused", [], ans.lines)
        if ans.plan.kind == "class":
            return "list", canon(data.get("members", [])), ans.lines
        if ans.plan.kind == "relative" and data:
            return ("yes" if data.get("own") and data.get("relative") else "no"), [], ans.lines
        return "refused", [], ans.lines
    rows = [r for t in ans.topics for r in t["out"]["rows"]]
    return _verdict_of_rows(rows), _affirmed(rows), ans.lines


# ---------------------------------------------------------------- one patient's material
class Patient:
    """What the three setups need about one patient: the frozen engine and the sentences of the letters."""

    def __init__(self, patient, saved, claims, readers, router=None, encoder=None, evidence=None):
        self.patient, self.saved, self.claims, self.readers = patient, saved, claims, readers
        self.router, self.encoder = router, encoder
        self.session = Session(saved, claims, patient, *readers, evidence=evidence)
        self.meta = self.session.evidence()["meta"]
        self.evidence = evidence
        self.sentences = [c for c in claims.values() if c.get("patient") == patient]
        self._vectors = None

    def asker(self, router=True, **kw) -> Asker:
        return Asker(self.saved, self.claims, self.readers, router=self.router if router else None, encoder=self.encoder,
                     evidence=self.evidence, **kw)

    def line(self, claim) -> str:
        meta = self.meta.get(claim["file"], {})
        where = " > ".join(x.rstrip(":") for x in (claim.get("lead"), claim.get("heading")) if x)
        return f"[{claim['file']}, {meta.get('date') or 'no date'}, {meta.get('origin')}] {where + ': ' if where else ''}{claim['text']}"

    def search(self, question, k) -> list:
        """The k best sentences (BM25 and, when an encoder is there, embeddings, merged by reciprocal rank). k=0: all of them."""
        if not k or k >= len(self.sentences):
            return self.sentences
        texts = [f"{c.get('heading', '')} {c['text']}" for c in self.sentences]
        index = BM25()
        for i, t in enumerate(texts):
            index.add(i, t)
        rankings = [[pid for pid, score in index.search(question, len(texts)) if score > 0]]
        if self.encoder is not None:
            import numpy as np
            encode = self.encoder                       # texts -> vectors, the same function the engine uses
            if self._vectors is None:
                v = np.asarray(encode(texts), dtype=np.float32)
                self._vectors = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
            q = np.asarray(encode([question]), dtype=np.float32)[0]
            rankings.append(np.argsort(-(self._vectors @ q), kind="stable").tolist())
        return [self.sentences[i] for i, _ in rrf(rankings)[:k]]


# ---------------------------------------------------------------- setup 2: plain RAG
RAG_SYSTEM = """You answer a clinician's question about ONE patient using only the sentences from that patient's letters given to you.
Never use outside knowledge about the patient and never invent anything.
verdict: yes | no | conflicting (the letters say different things about it) | not_in_letters | list (the question asks what or which).
items: the conditions, medicines or allergies your answer is about that the patient (or, for a family question, a relative) HAS. Empty otherwise.
answer: two or three plain sentences. Name the letter dates when they matter."""

RAG_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": VERDICTS}, "items": {"type": "array", "items": {"type": "string"}},
                                               "answer": {"type": "string"}}, "required": ["verdict", "items", "answer"]}


def rag(llm, patient: Patient, question: str, k: int = 10, earlier=()) -> Reply:
    found = patient.search(question, k)
    lines = [patient.line(c) for c in found]
    out = llm(RAG_SYSTEM, _talk(earlier) + "Sentences from the letters:\n" + "\n".join(lines) + f"\n\nQuestion: {question}", RAG_SCHEMA)
    verdict = out.get("verdict") if out.get("verdict") in VERDICTS else "refused"
    return Reply(verdict, canon(out.get("items", [])), out.get("answer", ""), "rag (unverified)",
                 understood=f"searched the letters, used {len(found)} sentence(s)", facts=lines)


def _talk(earlier) -> str:
    """The last few turns, so that 'and her medicines?' makes sense. The model keeps no memory of its own."""
    if not earlier:
        return ""
    return "Earlier in this conversation:\n" + "".join(f"- asked: {q}\n  answered: {a}\n" for q, a in list(earlier)[-4:]) + "\n"


# ---------------------------------------------------------------- the chat: the model answers, the records check it
# A question that asks what to DO is refused before the model sees it. A rule, so it behaves the same every time. It is narrow on
# purpose: "what should I know about her medicines?" asks what the letters record and must pass.
ASKS_ADVICE = re.compile(
    r"\b(prescribe|diagnose)\b|\b(do|would|can) you (recommend|suggest|advise)\b|"
    r"\bshould (i|we) (give|start|stop|increase|reduce|lower|raise|switch|change|add|treat|use)\b|"
    r"\bcan (i|we) (give|start)\b|\bsafe to (give|start|take|use|prescribe)\b|"
    r"\b(how (should|would|do) (i|we|you) treat|what (should|would) (i|we|you) (give|do))\b", re.IGNORECASE)


def checked(llm, patient: Patient, question: str, earlier=()) -> Reply:
    if ASKS_ADVICE.search(question):
        return Reply("refused", [], ADVICE + " You can ask what the letters record, for example about allergies or current medicines.",
                     "fixed message", understood="a request for advice")
    reply = rag(llm, patient, question, 0, earlier)
    reply.check = checker.check(patient.saved, patient.patient, question, reply.verdict, reply.items, reply.text, patient.sentences)
    reply.source = "model answer, " + reply.check.status.replace("_", " ")
    reply.understood = f"the model read all {len(patient.sentences)} sentences"
    return reply


# ---------------------------------------------------------------- earlier design: translator + system + checked wording
DRUG_CLASS_NAMES = list(concepts.DRUG_CLASSES)
TOPICS = sorted(c for c, (kind, _) in concepts.CONCEPTS.items() if kind != "lab" and c != "drug allergy")
ACTIONS = ["topic", "history", "allergies", "conflicts", "drug_class", "multi_step", "advice", "other"]

TRANSLATE_SYSTEM = """You translate a clinician's question into ONE operation of a records system. You do not answer it.
action:
  topic       the question is about one condition, symptom or medicine (yes/no, since when, a relative's, do the letters agree)
  history     asks what the patient has, takes, or what runs in the family: a list. Set want.
  allergies   anything about allergies
  conflicts   asks which things the letters disagree on, naming no particular topic
  drug_class  asks about a group of medicines (set drug_class)
  multi_step  needs a date of one event to look up something else ("what was taken before X was found")
  advice      asks what to prescribe, what to do, or for a diagnosis or opinion
  other       none of these, or the thing asked about is not in the topic list
topic: the entry of the list that means the same as the everyday words, else "none". Do not choose a merely related topic.
want: conditions | medicines | allergies | family | all
about: relative ONLY when the answer wanted is about a family member's own illness; otherwise patient (also when a relative is
       mentioned but the question is about the patient).
rewritten: the question in clear clinical words, with 'the patient' instead of names or pronouns."""


def translate(llm, question: str, earlier=()) -> dict:
    schema = {"type": "object", "properties": {
        "action": {"type": "string", "enum": ACTIONS}, "topic": {"type": "string", "enum": TOPICS + ["none"]},
        "drug_class": {"type": "string", "enum": DRUG_CLASS_NAMES + ["none"]},
        "want": {"type": "string", "enum": ["conditions", "medicines", "allergies", "family", "all"]},
        "about": {"type": "string", "enum": ["patient", "relative"]},
        "rewritten": {"type": "string"}}, "required": ["action", "topic", "drug_class", "want", "about", "rewritten"]}
    return llm(TRANSLATE_SYSTEM, _talk(earlier) + f"Question: {question}", schema)


def operate(patient: Patient, plan: dict):
    """Run the chosen operation on the frozen system. Returns (verdict, items, facts, understood) or None when it cannot."""
    action, topic, saved, pid = plan.get("action"), plan.get("topic"), patient.saved, patient.patient
    if action == "topic" and topic in TOPICS:
        out = patient.session.answer_topic(topic)
        rows = out["rows"]
        family = [r for r in rows if r["subject"] != "patient"]
        facts = out["lines"] + [f"{r['subject']} record, {r['status']}: \"{r['text']}\" ({r['file']}, {r['date']})" for r in rows]
        understood = f"looked up '{topic}'" + (f" (a relative is also named in {len(family)} record(s))" if family else "")
        if plan.get("about") == "relative":
            facts = [f"relative record: \"{r['text']}\" ({r['file']}, {r['date']})" for r in family]
            if not family:
                return "not_in_letters", [], [f"No record of a relative with {topic}."], f"looked up '{topic}' in the family"
            return "yes", canon(r["concept"] for r in family), facts, f"looked up '{topic}' in the family"
        return _verdict_of_rows(rows), _affirmed(rows), facts, understood
    if action == "history":
        want = plan.get("want") or "all"
        verdict, items, facts = from_history(history.summarize(saved, pid), want)
        return verdict, items, facts, f"the patient's record: {want}"
    if action == "allergies":
        out = patient.session.answer_topic(None, allergy=True)
        rows = out["rows"]
        facts = out["lines"] + [f"{r['status']}: \"{r['text']}\" ({r['file']}, {r['date']})" for r in rows]
        return _verdict_of_rows(rows), _affirmed(rows), facts, "all allergy records"
    if action == "drug_class" and plan.get("drug_class") in concepts.DRUG_CLASSES:
        name = plan["drug_class"]
        rows = [r for r in saved["ledger"] if r["patient"] == pid and r["concept"] in concepts.DRUG_CLASSES[name][1] and r["topic"] == "medicine"]
        if not rows:
            return "not_in_letters", [], [f"No {name} is in the letters."], f"the group '{name}'"
        facts = [f"{r['concept']}, {r['status']}: \"{r['text']}\" ({r['file']}, {r['date']})" for r in rows]
        return _verdict_of_rows(rows), _affirmed(rows), facts, f"the group '{name}'"
    if action in ("conflicts", "multi_step"):
        question = "Which topics have conflicts in the letters?" if action == "conflicts" else plan.get("rewritten", "")
        ans = patient.asker(router=False).ask(pid, question, force_plan=True)
        if ans.plan is None:
            return None
        verdict, items, facts = from_answer(ans)
        if verdict == "refused":
            return None
        return verdict, items, facts, f"a multi-step plan ({ans.plan.kind})"
    return None


WORD_SYSTEM = """You word the result of a records system for a clinician, in at most three plain sentences.
Use ONLY the facts given. Add no condition, medicine, dose, date, cause or advice that is not in them.
The reply already starts with the headline shown to you: do not repeat it and do not contradict it."""
WORD_SCHEMA = {"type": "object", "properties": {"sentences": {"type": "string"}}, "required": ["sentences"]}


def check_wording(text: str, facts: list, question: str, verdict: str) -> str:
    """'' when the wording adds nothing; else why it is thrown away. A limited check: names, numbers and a plain 'no'."""
    allowed = " ".join(facts) + " " + question
    known = {c for *_, c in concepts.find_names(allowed)}
    extra = sorted({c for *_, c in concepts.find_names(text)} - known)
    if extra:
        return f"names something not in the facts: {', '.join(extra)}"
    numbers = set(re.findall(r"\d+(?:\.\d+)?", allowed))
    numbers |= {n.lstrip("0") for n in numbers}
    for n in re.findall(r"\d+(?:\.\d+)?", text):
        if n not in numbers and n.lstrip("0") not in numbers:
            return f"contains a number that is not in the facts: {n}"
    if verdict == "yes" and re.search(r"\b(no history|does not have|no evidence|not have|denies)\b", text, re.IGNORECASE):
        return "says no where the records say yes"
    return ""


ADVICE = "I only report what is written in the letters. I cannot advise on treatment or make a diagnosis."


def combined(llm, patient: Patient, question: str, k: int = 10, earlier=()) -> Reply:
    plan = translate(llm, question, earlier)
    if plan.get("action") == "advice":
        return Reply("refused", [], ADVICE, "fixed message", understood="a request for advice")
    done = operate(patient, plan)
    if done is None:
        reply = rag(llm, patient, question, k, earlier)
        reply.understood = "no operation of the system fits, so this is from search only"
        return reply
    verdict, items, facts, understood = done
    worded = llm(WORD_SYSTEM, f"Question: {question}\nHeadline: {HEADLINE[verdict]}\nFacts:\n" + "\n".join(facts), WORD_SCHEMA)
    sentences = str(worded.get("sentences", "")).strip()
    why = check_wording(sentences, facts, question, verdict) if sentences else "the model returned nothing"
    text = f"{HEADLINE[verdict]} " + (sentences if not why else " ".join(facts[:4]))
    return Reply(verdict, items, text, "verified system", understood=understood, facts=facts, wording_rejected=why)


# ---------------------------------------------------------------- scoring the three setups the same way
def score(q: dict, reply: Reply) -> str:
    """correct | refused (declined; nothing wrong was said) | wrong."""
    gold = q["gold"]
    if reply.verdict == "refused":
        return "refused"
    if "verdicts" in gold:
        return "correct" if reply.verdict in gold["verdicts"] else "wrong"
    named = set(reply.items)
    return "correct" if set(gold["must"]) <= named <= set(gold["allowed"]) else "wrong"
