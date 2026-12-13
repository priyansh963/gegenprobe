"""One question about one patient, answered end to end: router -> (plan | topic -> filters -> pairs -> readers -> verifier) -> answer.

This is the engine behind scripts/answer.py, the evaluation of the test questions and the web app, so all three run the same code.
Nothing is printed here: the engine hands every line to two callbacks (log = the staged log, show = lines that are always shown,
for example a guessed topic) and returns an Answer with everything in it.

The models are passed in as functions, so the tests can run without them:
  readers  = (read, pair_reader, nli_reader)          see readers.make
  router   = function(question) -> {class: probability}      (None = no router)
  encoder  = function(list of texts) -> vectors, for the meaning link (MedEmbed); loaded only when a question needs it
"""
import json
import os
from dataclasses import dataclass, field

from gegenprobe import concepts, history, pipeline, planner
from gegenprobe.bm25 import BM25
from gegenprobe.session import Session, show_records


@dataclass
class Answer:
    question: str
    patient: str
    route: str | None = None                  # the router's class, or None when the router is off
    scores: dict | None = None
    plan: object = None                       # planner.Plan when a multi-step plan was run
    plan_result: object = None                # planner.Result
    status: str = "answered"                  # answered | refused (no topic, absent topic, too unsure)
    topic_line: str = ""
    topics: list = field(default_factory=list)   # one entry per topic: {"concept", "allergy", "out"} (out = Session.answer_topic)
    lines: list = field(default_factory=list)    # the plain-language answer
    hits: list = field(default_factory=list)     # BM25 hits behind a guessed topic
    history: dict | None = None                  # history.summarize(...) when the question was a broad history question


class Asker:
    def __init__(self, saved, claims, readers, router=None, encoder=None, use_planner=True, use_pair=True, use_nli=True, use_history=True,
                 tau=None, margin=None, log=None, show=None, evidence=None):
        self.saved, self.claims, self.readers = saved, claims, readers
        self.router, self.encoder_factory = router, encoder
        self.use_history = use_history
        self.use_planner, self.use_pair, self.use_nli = use_planner, use_pair, use_nli
        self._tau, self._margin = tau, margin
        self.log = log or (lambda *a: None)
        self.show = show or (lambda *a: None)
        self.evidence = evidence
        self._linker = None

    # ---- settings read from the run files, when not given
    def tau(self):
        if self._tau is None:
            self._tau = float(json.load(open("runs/linking_compare.json"))["tau"])
        return self._tau

    def margin(self):
        if self._margin is None:
            self._margin = float(json.load(open("runs/link_margin.json"))["margin"]) if os.path.exists("runs/link_margin.json") else 0.0
        return self._margin

    def linker(self):
        if self._linker is None:
            encode = self.encoder_factory
            if encode is None:
                from gegenprobe import dense
                encode = dense.MODELS["medembed-small"]().queries
            self._linker = concepts.EmbeddingLinker(encode, threshold=self.tau())
        return self._linker

    # ---- the question
    def ask(self, patient, question, force_plan=False) -> Answer:
        log, show, saved = self.log, self.show, self.saved
        ans = Answer(question, patient)
        log(f"STAGE 1  question: {question!r}   patient: {patient}")

        # 1b. a broad history question names no topic: answered from the ledger (history.py), before the router
        if self.use_history and history.is_history(question):
            ans.route, ans.history = "history", history.summarize(saved, patient)
            ans.lines = history.lines_of(ans.history)
            log("STAGE 2  history question (rule): answered from the ledger, newest record of every topic")
            show("\n=== ANSWER ===")
            for line in ans.lines:
                show(line)
            return ans

        # 2. the router
        if self.router is not None:
            ans.scores = self.router(question)
            ans.route = max(ans.scores, key=ans.scores.get)
            log("STAGE 2  router: " + "  ".join(f"{c} {p:.2f}" for c, p in sorted(ans.scores.items(), key=lambda kv: -kv[1])) + f"   -> {ans.route}")
        else:
            log("STAGE 2  router: off")
        kind = ans.route
        read, pair_reader, nli_reader = self.readers
        session = Session(saved, self.claims, patient, read, pair_reader, nli_reader, self.use_pair, self.use_nli, log=log, evidence=self.evidence)

        # 2b. a multi-step question: a typed plan, run step by step
        plan = planner.make_plan(question) if (self.use_planner and (kind == "multi" or force_plan)) else None
        if kind == "multi" and plan is None:
            log("STAGE 3  router says multi-step, but no plan pattern fits: answered as one step" if self.use_planner
                else "STAGE 3  router says multi-step, but the planner is off: answered as one step")
        if plan:
            log(f"STAGE 3  plan ({plan.kind}): " + " -> ".join(f"{st.op}" for st in plan.steps))
            for st in plan.steps:
                log(f"           {st.op}: {st.detail}")
            result = planner.execute(plan, saved, patient, self.claims, session)
            for line in result.trace:
                log(line)
            ans.plan, ans.plan_result, ans.lines = plan, result, list(result.lines)
            show("\n=== ANSWER ===")
            for line in ans.lines:
                show(line)
            return ans

        # 3. the topic
        topics, concept, how, allergy = self._topic(patient, question, kind, ans)
        if ans.status == "refused":
            return ans
        ans.topic_line = f"STAGE 3  topic: {'all allergies' if allergy else (', '.join(topics) if topics else concept)}   (found by {how})"
        if how != "dictionary lookup":
            show(ans.topic_line)
        else:
            log(ans.topic_line)
        if concept is None and not allergy:
            known = sorted({r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] != "lab"})
            ans.status, ans.lines = "refused", [f"No topic found in the question. Topics in {patient}'s letters: {', '.join(known)}"]
            show(ans.lines[0])
            return ans

        # 4-7. each topic through the session
        for one in (topics or [concept]):
            if topics and len(topics) > 1:
                show(f"\n##### {one} #####")
            window = pipeline.parse_time(question)
            out = session.answer_topic(one, allergy, window, pipeline.relative_words(question), kind)
            show_records(out["records"], log, show)
            show("\n=== ANSWER ===")
            for line in out["lines"]:
                show(line)
            ans.topics.append({"concept": one, "allergy": allergy, "out": out})
            ans.lines += ([f"## {one}"] if topics and len(topics) > 1 else []) + out["lines"]
        return ans

    def _refuse(self, ans, message):
        ans.status, ans.lines = "refused", message.split("\n")
        self.show(message)
        return None, None, "", False

    def _topic(self, patient, question, kind, ans):
        """Returns (topics or None, concept or None, how, allergy). Sets ans.status = refused with ans.lines when it cannot go on."""
        saved = self.saved
        allergy = "allerg" in question.lower()
        if allergy:
            return None, None, "the word 'allerg' in the question", True
        drug_class = concepts.link_class(question)       # 'blood thinner' is a group of drugs: the record decides which one
        concept = None if drug_class else concepts.link_dictionary(question)
        how, topics = "dictionary lookup", None
        if drug_class:
            phrase, members = drug_class
            have = [c for c in members if any(r["concept"] == c and r["patient"] == patient and r["topic"] not in ("allergy", "lab")
                                              for r in saved["ledger"])]
            if not have:
                self._refuse(ans, f"STAGE 3  topic: drug class '{phrase}' (table: {', '.join(members)})\nNo {phrase} in {patient}'s letters.")
                return None, None, "", False
            return have, have[0], (f"drug class table: '{phrase}' -> {', '.join(have)} (the ones in {patient}'s letters; "
                                   f"the table lists {', '.join(members)})"), False
        if concept is not None:
            return None, concept, how, False

        corpus = [r for r in saved["ledger"] if r["patient"] == patient and r["topic"] not in ("lab", "allergy")]
        texts = [f"{self.claims[r['id']]['heading']} {r['text']}" for r in corpus]
        # the meaning link looks only at topics this patient's letters actually contain (the best topic overall may be absent)
        tau, margin, linker = self.tau(), self.margin(), self.linker()
        mention = concepts.mention_of(question)
        mine = {r["concept"] for r in saved["ledger"] if r["patient"] == patient and r["topic"] != "lab"}
        near = linker.top_concepts(mention, mine)
        gap = concepts.gap_of(near)
        best_any, score_any = linker.scores([mention])[0]
        absent = f"No {best_any} in {patient}'s letters. " if score_any >= tau and best_any not in mine else ""

        def refuse(why):
            self._refuse(ans, f"STAGE 3  topic: not sure. {absent}{why}\n"
                              f"Closest topics that {patient}'s letters do have: " + ", ".join(f"{c} ({v:.2f})" for c, v in near)
                              + "\nAsk again with the topic's name.")
            return None, None, "", False

        if kind == "meaning":
            best, score = near[0] if near else (None, 0.0)
            if score >= tau and gap >= margin:
                return None, best, (f"meaning link (MedEmbed, {mention!r} -> {best}, similarity {score:.2f} >= {tau}, gap {gap:.2f} >= {margin}, "
                                    f"among the patient's own topics)"), False
            if score >= tau:
                return refuse(f"The closest meaning ({best}, similarity {score:.2f}) is too close to the next topic (gap {gap:.2f} < {margin}).")
            return refuse(f"The closest meaning ({best}, similarity {score:.2f}) is under the cut-off {tau}.")

        index = BM25()
        for i, t in enumerate(texts):
            index.add(i, t)
        search = lambda q, t, k: [pid for pid, score in index.search(q, k) if score > 0]
        how = "BM25 search, a guess from the best matching claims"
        concept, hits = pipeline.retrieve_topic(corpus, texts, question, search)
        for h in hits:
            line = f"           hit: {h['text']!r} ({h['concept']}) [{h['file']}]"
            ans.hits.append(line)
            self.show(line)                              # a guessed topic is never hidden
        if concept is not None:
            best, score = near[0] if near else (None, 0.0)
            guess = concept
            concept, note = pipeline.second_opinion(guess, best, score, tau, near, gap, margin)
            if concept is None:
                return refuse(f"BM25 guessed {guess!r}, but {note}.")
            how += f"; {note}"
        return None, concept, how, False
