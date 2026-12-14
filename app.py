"""gegenprobe web app.   streamlit run app.py

Four tabs: Ask (a question with its route, answer and quoted evidence) | Letters (the patient's letters, add a new one) |
Conflict overview (every topic checked) | Results (the evaluation, read from the run files).
The app only shows what the engine returns (gegenprobe.workspace / gegenprobe.ask); it adds no logic of its own.
"""
import importlib
import json
import os
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="gegenprobe", layout="wide")


@st.cache_resource(show_spinner="Loading the models (once)...")
def engine():
    """The workspace with the real models. GEGENPROBE_ENGINE=module:function swaps in another one (used by the tests)."""
    custom = os.environ.get("GEGENPROBE_ENGINE")
    if custom:
        module, function = custom.split(":")
        return getattr(importlib.import_module(module), function)()
    from gegenprobe import readers, router_model
    from gegenprobe.doctype import DocumentTypeClassifier, text_of
    from gegenprobe.workspace import Workspace
    clf = DocumentTypeClassifier()
    texts, labels = [], []
    for f in sorted(Path("data/key").glob("P*.json")):
        key = json.loads(f.read_text())
        if key["split"] == "train":
            for d in key["documents"]:
                texts.append(text_of(Path("data/corpus") / key["patient"] / d["file"]))
                labels.append(d["type"])
    clf.fit(texts, labels)
    net, tok = router_model.load("data/models/router_bge_s42")
    ws = Workspace("data/workspace", readers.make(), typer=clf.predict,
                   router=lambda q: router_model.predict_proba(net, tok, [q])[0])   # the meaning-link encoder loads itself when needed
    ws.seed(sorted(json.loads(f.read_text())["patient"] for f in Path("data/key").glob("P*.json")
                   if json.loads(f.read_text())["split"] == "tune"))
    return ws


ws = engine()
st.title("gegenprobe: do the letters agree with each other?")
st.caption("Synthetic patients only. Every answer quotes the sentences it rests on; when the checks disagree, it says so instead of guessing.")
patient = st.sidebar.selectbox("Patient", ws.patients())
st.sidebar.write(f"{len(ws.letters(patient))} letters")
mode = st.sidebar.radio("Version", ["1: evidence view", "2: chat"], help="Version 1 is the system alone. Version 2 adds a local language model on top.")
st.sidebar.markdown("**Answer kinds**  \n:green[verified] a conflict or difference all checks agree on  \n:orange[sent to a human] the checks disagree")


def show_record(n, r):
    a, b = r["pair"]["a"], r["pair"]["b"]
    verified = r["check"]["verdict"] == "verified"
    title = f"pair {n}: {r['answer'].upper()}  ({'verified' if verified else 'sent to a human'})"
    with st.expander(title, expanded=n == 1):
        left, right = st.columns(2)
        for column, c, name in ((left, a, "earlier"), (right, b, "later")):
            where = " > ".join(x.rstrip(":") for x in (c.get("lead"), c.get("heading")) if x)
            column.markdown(f"**{name}**: “{c['text']}”  \n{where or '-'} · `{c['file']}` · {c.get('date') or 'no date'} · {c.get('origin')}")
        st.markdown(f"rules reader: **{r['answer']}** · fine-tuned pair model: **{r['pair_model']}** · NLI model: **{r['nli_reading']}**")
        problems = r["check"]["evidence"] + r["check"]["readers"]
        (st.success if verified else st.warning)("All checks agree." if verified else "Stopped: " + "; ".join(problems))


def show_answer(ans):
    if ans.route:
        st.markdown(f"**Route:** `{ans.route}`" + (" · " + " · ".join(f"{c} {p:.2f}" for c, p in sorted(ans.scores.items(), key=lambda kv: -kv[1])[:3]) if ans.scores else ""))
    if ans.plan:
        st.markdown(f"**Multi-step plan ({ans.plan.kind}):** " + " → ".join(s.op for s in ans.plan.steps))
    if ans.history:
        st.markdown("\n".join(l if l.startswith("- ") else f"**{l}**" for l in ans.lines))
        return
    box = st.error if ans.status == "refused" else st.info
    box("\n\n".join(ans.lines) if ans.lines else "No answer.")
    for t in ans.topics:
        records = t["out"]["records"]
        if records:
            st.markdown(f"**Evidence for {t['concept'] or 'allergies'}** ({len(records)} pair(s) compared)")
            for n, r in enumerate(records, 1):
                show_record(n, r)


@st.cache_resource(show_spinner=False)
def language_model():
    """The local model. GEGENPROBE_LLM_STUB=module:function swaps in a stand-in (used by the tests)."""
    custom = os.environ.get("GEGENPROBE_LLM_STUB")
    if custom:
        module, function = custom.split(":")
        return getattr(importlib.import_module(module), function)()
    from gegenprobe import llm
    return llm.Ollama()


def chat_patient(pid):
    """What the chat needs about this patient, rebuilt from the current letters each time (a new upload counts at once)."""
    from gegenprobe import chat
    state = ws.state(pid)
    encoder = ws.encoder
    if encoder is None and not os.environ.get("GEGENPROBE_ENGINE"):
        encoder = medembed
    return chat.Patient(pid, state["saved"], state["claims"], ws.readers, router=ws.router, encoder=encoder, evidence=state["evidence"])


@st.cache_resource(show_spinner=False)
def embedding_model():
    from gegenprobe import dense
    return dense.MODELS["medembed-small"]()


def medembed(texts):
    return embedding_model().queries(texts)


def show_reply(reply):
    st.markdown(reply.text)
    check = reply.check
    if check is not None:
        for line in check.conflicts:
            st.warning(f"**The letters disagree.** {line}")
        for line in check.problems:
            st.error(f"**Check this answer:** {line}")
        if check.status == "agrees":
            st.success(f"Matches the claim records ({', '.join(check.topics) or 'allergies'}).")
        elif check.status == "not_checked":
            st.info("Not checked: no topic here that the claim records can be compared with.")
        if check.evidence:
            with st.expander("Evidence from the claim records"):
                for r in check.evidence:
                    st.markdown(f"- {r['status']}: \u201c{r['text']}\u201d `{r['file']}` · {r['date'] or 'no date'} · {r['origin']}")
    if check is None:
        st.caption(f"Fixed message ({reply.understood}); the language model was not asked.")
    else:
        st.caption(f"Written by a local language model; {reply.understood}. It can be wrong: read the evidence.")


def chat_view(pid):
    from gegenprobe import chat
    st.caption("Ask in your own words. A local language model answers from this patient's letters; the evidence system then checks "
               "the answer and warns about conflicts and gaps. Synthetic data only. No diagnosis or treatment advice.")
    turns = st.session_state.setdefault("chats", {}).setdefault(pid, [])
    for question, reply in turns:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            show_reply(reply)
    question = st.chat_input(f"Ask about {pid}")
    if not question:
        return
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Reading the letters..."):
                reply = chat.checked(language_model(), chat_patient(pid), question, earlier=[(q, r.text) for q, r in turns])
        except RuntimeError as error:
            st.error(str(error))
            return
        show_reply(reply)
    turns.append((question, reply))
    log = Path(os.environ.get("GEGENPROBE_CHAT_LOG", "data/chat_log.jsonl"))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({"patient": pid, "question": question, "verdict": reply.verdict, "source": reply.source,
                            "source": reply.source, "problems": reply.check.problems if reply.check else [],
                            "conflicts": reply.check.conflicts if reply.check else [], "reply": reply.text}) + "\n")


if mode.startswith("2"):
    chat_view(patient)
    st.stop()

@st.cache_resource(show_spinner="Loading the entity model (once)...")
def tagger():
    """The fine-tuned entity tagger, or None when it is not on this machine (the rules are then used alone)."""
    folder = "data/models/ner_bge_s42"
    if os.environ.get("GEGENPROBE_ENGINE") or not Path(folder).exists():
        return None
    from gegenprobe import ner_model
    model, tokenizer = ner_model.load(folder)
    return lambda texts: ner_model.predict(model, tokenizer, texts)


def patient_sentences(pid):
    return [c for c in ws.state(pid)["claims"].values() if c.get("patient") == pid]


tab_ask, tab_letters, tab_overview, tab_compare, tab_entities, tab_results = st.tabs(
    ["Ask", "Letters", "Conflict overview", "Compare retrieval", "Entities and relations", "Results"])

with tab_ask:
    examples = ["What is the patient's medical history?", "Does the patient have essential hypertension?", "Is the patient on a blood thinner?", "Which topics have conflicts in the letters?",
                "What medicines were noted after the first referral?", "What is the most recent allergy entry?"]
    cols = st.columns(len(examples))
    for col, text in zip(cols, examples):
        if col.button(text, use_container_width=True):
            st.session_state["question"] = text
    question = st.text_input("Question", key="question", placeholder="e.g. is there a conflict about aspirin?")
    if st.button("Ask", type="primary") and question:
        trace = []
        with st.spinner("Reading the letters..."):
            st.session_state["answer"] = (patient, question, ws.ask(patient, question, log=trace.append), trace)
    if "answer" in st.session_state and st.session_state["answer"][0] == patient:
        _, asked, ans, trace = st.session_state["answer"]
        st.markdown(f"##### {asked}")
        show_answer(ans)
        with st.expander("How it got there (the steps)"):
            st.code("\n".join(trace) or "(no steps logged)")

with tab_letters:
    if "flash" in st.session_state:
        kind, text = st.session_state.pop("flash")
        getattr(st, kind)(text)
    st.dataframe(ws.letters(patient), use_container_width=True, hide_index=True)
    st.markdown("#### Add a letter")
    st.caption("A new letter is checked for exact and near copies, its type and date are read from its text, and only this patient's claims are rebuilt.")
    upload = st.file_uploader("pdf, docx, txt or html", type=["pdf", "docx", "txt", "html"])
    origin = st.radio("Who supplied it?", ["member", "official"], horizontal=True)
    if upload is not None and st.button("Add this letter"):
        path = Path(tempfile.mkdtemp()) / upload.name
        path.write_bytes(upload.getvalue())
        try:
            got = ws.add_letter(patient, path, origin)
        except Exception as error:
            st.session_state["flash"] = ("error", f"Could not read this file: {error}")
        else:
            if not got["added"]:
                st.session_state["flash"] = ("warning", "This exact file is already stored. Nothing was added.")
            else:
                note = f"Added {got['file']}: type **{got['type']}**, date **{got['date'] or 'not found'}**, {got.get('claims', 0)} claims."
                if got["similar"]:
                    label, name, score = got["similar"]
                    note += f"  \nThis looks like {name} ({label.replace('_', ' ')}, similarity {score:.2f}). It was added, but flagged."
                st.session_state["flash"] = ("warning" if got["similar"] else "success", note)
        st.rerun()

with tab_overview:
    st.caption("Runs the conflict check on every topic of this patient. Real conflicts are shown only when every check agrees.")
    if st.button("Check all topics"):
        with st.spinner("Checking every topic..."):
            st.session_state["overview"] = (patient, ws.overview(patient))
    if "overview" in st.session_state and st.session_state["overview"][0] == patient:
        rows, detail = [], []
        for item in st.session_state["overview"][1]:
            records = item["records"]
            verified = [r for r in records if r["check"]["verdict"] == "verified"]
            rows.append({"topic": item["topic"], "pairs": len(records), "verified real conflict": sum(r["answer"] == "real conflict" for r in verified),
                         "verified other": len(verified) - sum(r["answer"] == "real conflict" for r in verified), "sent to a human": len(records) - len(verified)})
            detail.append(item)
        st.dataframe(rows, use_container_width=True, hide_index=True)
        for item in detail:
            flagged = [r for r in item["records"] if r["check"]["verdict"] != "verified" or r["answer"] == "real conflict"]
            if flagged:
                st.markdown(f"**{item['topic']}**")
                for n, r in enumerate(flagged, 1):
                    show_record(n, r)

with tab_compare:
    from gegenprobe import views
    st.caption("The same question searched in different ways over this patient's sentences. Scores are not comparable between methods.")
    query = st.text_input("Search for", key="search_query", placeholder="e.g. high blood sugar")
    k = st.slider("How many results", 3, 10, 5)
    if query:
        encoder = ws.encoder if os.environ.get("GEGENPROBE_ENGINE") else medembed
        found = views.compare_retrieval(patient_sentences(patient), query, encoder, k)
        if ws.router is not None:
            scores = ws.router(query)
            st.markdown(f"The router reads this as a **{max(scores, key=scores.get)}** question.")
        for column, (name, hits) in zip(st.columns(len(found) or 1), found.items()):
            column.markdown(f"**{name}**")
            for n, (sentence, score) in enumerate(hits, 1):
                column.markdown(f"{n}. {sentence['text']}  \n`{sentence['file']}` · {score:.3f}")
            if not hits:
                column.write("Nothing found.")

with tab_entities:
    from gegenprobe import views
    st.caption("Named entities and the relations between them, per letter (uploaded letters too). Shown here for inspection.")
    mine = patient_sentences(patient)
    letter = st.selectbox("Letter", sorted({c["file"] for c in mine}))
    things, links = views.extract([c for c in mine if c["file"] == letter], tagger())
    st.markdown(f"**Entities ({len(things)})**")
    st.dataframe(things, use_container_width=True, hide_index=True)
    st.markdown(f"**Relations ({len(links)})**")
    st.dataframe(links, use_container_width=True, hide_index=True)

with tab_results:
    runs = Path("runs")

    def load(name):
        path = runs / name
        return json.loads(path.read_text()) if path.exists() else None

    st.markdown("#### The 50 independent test questions")
    shown = False
    for variant in ("full", "no-router", "no-planner", "plain-nli"):
        results = load(f"test_queries_{variant}.json")
        if results:
            shown = True
            groups = {}
            for r in results:
                g = groups.setdefault(r["group"], {"questions": 0, "correct": 0, "wrong": 0, "abstained": 0, "refused": 0, "missing": 0, "crashed": 0})
                g["questions"] += 1
                g[r["outcome"]] += 1
            st.markdown(f"**{variant}**")
            st.dataframe([{"group": k, **v, "accuracy": round(v["correct"] / v["questions"], 3)} for k, v in groups.items()], hide_index=True)
    if not shown:
        st.info("Not run yet: python scripts/eval_queries.py --final")
    for title, name in (("Router (kind of question)", "router_compare.json"), ("Near-duplicate detection", "duplicates_eval.json"),
                        ("Multi-step planner", "planner_eval.json"), ("Overview vs planted conflicts", "overview_eval.json"),
                        ("Speed", "latency.json"), ("Search depth", "experiments_g_depth.json"), ("Exact vs approximate search", "experiments_g_ann.json"),
                        ("Chunk size", "experiments_g_chunk.json")):
        data = load(name)
        if data is not None:
            with st.expander(title):
                st.json(data, expanded=False)
