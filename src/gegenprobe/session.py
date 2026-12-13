"""Everything needed to answer about ONE topic of ONE patient, kept in one place so that a single question (scripts/answer.py)
and a multi-step plan (planner.py) run the same code.

answer_topic(): topic claims -> time and relative filters -> candidate pairs -> three readers -> verifier -> a few plain lines.
The readers are passed in as functions, so the models can be loaded late (only when a pair exists) and replaced in tests.
"""
import json
from pathlib import Path

from gegenprobe import docmeta, pipeline
from gegenprobe.loading import load_document


class Session:
    def __init__(self, saved, claims, patient, read, pair_reader, nli_reader, use_pair=True, use_nli=True,
                 corpus="data/corpus", key="data/key", log=None, evidence=None):
        self.saved, self.claims, self.patient = saved, claims, patient
        self.rows = {r["id"]: r for r in saved["ledger"]}
        self.read, self.pair_reader, self.nli_reader = read, pair_reader, nli_reader
        self.use_pair, self.use_nli = use_pair, use_nli
        self.corpus, self.key = Path(corpus), Path(key)
        self.log = log or (lambda *a: None)
        self._evidence = evidence          # given for uploaded letters (they have no key file); otherwise read from the corpus

    def evidence(self) -> dict:
        """The letters' own text, their dates and origins, and the stored claims: what the verifier checks quotes against."""
        if self._evidence is None:
            key = json.loads((self.key / f"{self.patient}.json").read_text())
            texts = {d["file"]: "\n".join(x.text for x in load_document(self.corpus / self.patient / d["file"])) for d in key["documents"]}
            resolved = docmeta.resolve_patient(texts)
            self._evidence = {"text": texts, "claims": self.claims,
                              "meta": {d["file"]: {"date": resolved[d["file"]]["date"], "origin": d["origin"]} for d in key["documents"]}}
        return self._evidence

    def answer_topic(self, concept, allergy=False, window=None, words=None, router_kind=None) -> dict:
        log = self.log
        topic_rows = pipeline.topic_claims(self.saved, self.patient, concept, allergy)
        if window:
            topic_rows, undated = pipeline.apply_time(topic_rows, window)
            log(f"STAGE 4  time filter: {window}; {len(topic_rows)} claim(s) left" + (f", {undated} undated claim(s) dropped" if undated else ""))
        elif router_kind == "time":
            log("STAGE 4  router says time, but no date or 'latest/earliest' was found: no time filter applied")
        relative_rows = None
        if words is not None:
            relative_rows = pipeline.filter_relatives(topic_rows, words, self.claims)
            log(f"STAGE 4  relative filter: {words or 'any relative'}; {len(relative_rows)} claim(s) about a relative")
        elif router_kind == "relation":
            log("STAGE 4  router says relation, but no relative is named: no relation filter applied (causes, authors and drug-for-illness are not filtered)")
        selected = pipeline.select_pairs(self.saved, self.patient, concept, allergy)
        pairs = [pipeline.to_pair(p, self.rows, self.claims) for p in selected]
        if window:
            kept_dates = {r["date"] for r in topic_rows}
            pairs = [p for p in pairs if pipeline.pair_in_window(p, window, kept_dates)]
        if relative_rows is not None:
            ids = {r["id"] for r in relative_rows}
            pairs = [p for p in pairs if p["a"]["id"] in ids or p["b"]["id"] in ids]
        log(f"STAGE 5  candidate pairs left: {len(pairs)}")
        records = []
        if pairs:
            records = pipeline.answer_pairs(pairs, self.read, self.pair_reader, self.nli_reader, self.evidence(), self.use_pair, self.use_nli)
        if relative_rows is not None:
            lines = pipeline.summarise_relatives(relative_rows, self.claims)
        else:
            lines = pipeline.summarise(topic_rows, records)
            if window and not topic_rows:
                lines = ["No claim about this topic falls inside that time window (letters without a date cannot be placed in time)."]
            if window and window.get("pick"):
                lines.insert(0, f"({window['pick']} letter only: {topic_rows[0]['date'] if topic_rows else 'none'})")
        return {"rows": topic_rows, "records": records, "lines": lines, "relative_rows": relative_rows, "pairs": pairs}


def show_records(records, say, show=print):
    """The per-pair log (stage 6 and 7) and the quoted answer for each pair."""
    for n, r in enumerate(records, 1):
        a, b, f = r["pair"]["a"], r["pair"]["b"], r["fields"]
        say(f"\n--- pair {n}: differ in {', '.join(r['pair']['differs'])}")
        say(f"STAGE 6  A  {pipeline.context_of(a) or '-'}: {a['text']!r}  ({a['file']}, {a['date']}, {a['origin']})")
        say(f"         B  {pipeline.context_of(b) or '-'}: {b['text']!r}  ({b['file']}, {b['date']}, {b['origin']})")
        say(f"         rules reader   A: {f[0]['status']}/{f[0]['subject']} {f[0]['value'] or '-'}   B: {f[1]['status']}/{f[1]['subject']} {f[1]['value'] or '-'}  -> {r['answer']}")
        say(f"         pair model     -> {r['pair_model']}")
        top = max(r["nli"], key=r["nli"].get)
        say(f"         NLI            -> {top} ({r['nli'][top]:.2f}), read plainly as {r['nli_reading']}")
        c = r["check"]
        say(f"STAGE 7  verifier       -> {c['verdict']}" + "".join(f"\n           evidence: {p}" for p in c["evidence"]) + "".join(f"\n           readers: {p}" for p in c["readers"]))
        shown = c["verdict"] == "verified"
        headline = r["answer"].upper() if shown else f"SENT TO A HUMAN ({c['verdict']}; the rules reader said: {r['answer']})"
        show(f"\n[{r['pair']['patient']}] {headline}")
        show(f"   earlier: {pipeline.context_of(a) or '-'}: {a['text']!r}  [{a['file']}, {a['date']}, {a['origin']}]")
        show(f"   later:   {pipeline.context_of(b) or '-'}: {b['text']!r}  [{b['file']}, {b['date']}, {b['origin']}]")
