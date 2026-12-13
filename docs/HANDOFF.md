# gegenprobe: handoff (written Sun 13 Dec 2026, 17:20 Berlin)

## 1. Who and what
Priyansh (MSc Applied Data Science and AI, SRH Heidelberg) is building, alone, an NLP exam project. **Presentation: Tuesday 15 Dec 2026.** About 1.3 days remain. He is free of college and shifts until then.
System: `gegenprobe`, a multi-document clinical investigation system over synthetic (Synthea) patients. It finds contradictions between a patient's letters, extracts entities and relations, gives traceable answers, and separates supported facts, conflicts, differences, inferences and missing information. Professor Swati approved it on 10 Dec: "make sure the focus is on NLP techniques for identifying and evaluating contradictions rather than on medical analysis itself. Using synthetic data is also perfectly acceptable."
Repo: GitHub private `priyansh963/gegenprobe`; local `/Users/priyanshrangwala/Projects/gegenprobe`. `data/` is not committed; `runs/` and code are.

## 2. Exam requirements (he insists everything in the PDF must be there)
- A: >=3 formats, auto classification, duplicate/near-duplicate detection, NER and relation extraction, metadata, incremental addition without rebuild.
- B: >=3 retrieval approaches incl. lexical and semantic, auto select/combine by query, exact/semantic/temporal/relationship queries, >=1 algorithm from scratch with maths.
- C: >=3 of intent classification, semantic similarity, NER, NLI, contradiction detection, ambiguity resolution, relation extraction; train/fine-tune >=1; compare to a baseline.
- D: multi-document multi-step retrieval and decomposition. E: conflicts vs differences (period/entity/scope/terminology). F: verification, abstention, verifier evaluated independently (also "missing information").
- G: experiments on model size, chunk size, depth, embedding model, exact vs ANN, latency.
- Section 5: >=50 independently verified test queries separate from training/tuning, with baselines, ablation, failure analysis.
- Section 6: app, code, dataset, report, AI-usage declaration.

## 3. How the user wants to work (stored preferences, follow them)
- Every task goes: explain -> discuss -> HIS decision -> code. He takes every decision. He likes question rounds (AskUserQuestion).
- Explanations in English only, plain simple language ("like I am 5" when asked), with examples and edge cases. Never Gujarati. Read actual file contents before explaining code. Prefer distinctive approaches over generic ones. Wants varied-shape diagrams, not square blocks.
- Lead with the next action, number multi-step work, give time estimates, one small block of commands at a time, say where to paste it. Label claims as measured / read in the code / my reading / not tested; keep numbers traceable to a run file or code line.
- He runs Mac commands (training, comparisons, anything needing models) and pastes the output; Claude runs VM tests (VM has no torch/sklearn).
- He has no medical knowledge, so medical labels Claude writes (router labels for time/relation/multi, the drug-class table, hard-pair labels, meaning/absent test groups) are Claude's and are flagged as such in the report.
- **He commits and pushes himself. NEVER commit or push a .env file, in any situation.** `.env`, `.env.*`, `*.pem`, `*.key` are in `.gitignore`. API keys go in environment variables only. Commit commands must be single-line with multiple -m flags:
  `git add -A && git commit -m "<msg>" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01JjxJTYCf8NMpCT66v83gNq" && git push`
- Nothing is cut from the plan yet. If time is short, cut order: MiniLM comparison, extras (RAG baseline, chat view), then polish. Never cut: the 50 queries, report, AI-usage declaration, a working demo.
- **Study guide wanted at the end** (his request): one entry per component/concept/model/part: what it is in general, how we use it, what change it makes and how it improves the project, and how and why this strategy was chosen, so he can answer the professor. Deliver as a Doc/page. Not started.

## 4. Environment
- His Mac (Python 3.14, `.venv`, torch, MPS) runs models. He must `pip install streamlit` (done; he ran the app once).
- Device VM (python3.10, numpy; streamlit 1.65 installed; no torch/sklearn) runs tests at `$HOME/mnt/gegenprobe` via `device_bash`. Test command: `PYTHONPATH=src:tests PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider -q`. **Last full run: 273 passed.**
- Files written with the cloud Write tool do NOT land in his repo; use `device_bash` heredocs or python edits.
- He has a GPU server (details NOT yet given: location, access, GPU memory) and a Claude API key with $20 (not needed if Ollama is used).

## 5. What is built (src/gegenprobe, scripts, tests)
Retrieval: `bm25.py` (BM25 from scratch, k1=1.2, b=0.75), `dense.py` (MedEmbed-small default; bge-small/base available), RRF fusion (k=60), router (5 classes exact/meaning/time/relation/multi: rule baseline, Naive Bayes from scratch, fine-tuned BGE-small head), `ann.py` (LSH from scratch).
Concept linking (`concepts.py`): dictionary, then EmbeddingLinker (MedEmbed, tau 0.75), then drug-class table (`DRUG_CLASSES`, Claude's, not clinician-checked).
Documents: `docmeta.py` (dates, ambiguity), `store.py` (SQLite, SHA-256 dedupe, append-only, MinHash near-copy flag: "add but flag"), `doctype.py` (Naive Bayes from scratch, letterhead weight 6), `ingest.py` (`build_state`: letters -> claims -> ledger -> pairs for one patient), `workspace.py` (`Workspace`: seed, add_letter, ask, overview, uploads survive restarts).
Patient layer: claims with status/subject/time heads (fine-tuned BGE-small), ledger and candidate pairs, five difference reasons (`reasons.py`), three readers in `readers.py` (rules; NLI `cross-encoder/nli-deberta-v3-small` now with heading/lead context; fine-tuned pair model), verifier (verified / abstain: readers disagree / abstain on evidence), `session.py`, `planner.py` (4 plan types: anchored, class, relative, overview).
Engine: `ask.py` (`Asker`, shared by `scripts/answer.py`, the app and the evaluation; returns `Answer`; `use_history` flag), `history.py` (NEW: broad history questions answered from the ledger, newest record per topic, no model; strict rule that takes none of the 50 frozen questions; flags "records differ: see the conflict overview").
Evaluation: `scoring.py`, `scripts/make_test_queries.py` -> `datasets/test_queries.json` (50 questions T01-T50 on test patients P04, P12, P14, P15, P17, P34, P35, P37; gold computed from `data/key`; wording never changed after seeing parses; known expected failure T22 "polyp" alone), `scripts/eval_queries.py --final [--variant full|no-router|no-planner|plain-nli]`, `eval_doctype.py`, `eval_overview.py`, `latency.py`, `experiments_g.py` (depth, ann, chunk), `compare_*`.
App: `app.py` (Streamlit; run `streamlit run app.py`): tabs Ask / Letters (upload, origin, duplicate and near-copy messages) / Conflict overview / Results (reads runs/*.json). Seeds the 8 tune patients, never test. Tests: `tests/test_app.py` (AppTest with stand-in models via `tests/app_stub.py`, env var GEGENPROBE_ENGINE).
Docs: `docs/AI_USAGE.md` (rows added through history/app), README.md stale ("skeleton only"), CONSTRAINTS.md stale (says 114 hard sentences; there are 145), the Claude Doc "gegenprobe: what we built, stage by stage" and artifact "How gegenprobe works" are stale.

## 6. Measured results (tune patients unless stated; verify against runs/*.json)
- Router (140 selection questions): rule 0.750, Naive Bayes 0.786, fine-tuned BGE 0.921/0.907/0.907 (seeds 42/43/44). Fine-tuned minus rule about +0.16 (proven), minus NB +0.12 to +0.14 (proven). Router mistakes: short exact queries -> meaning; multi vs time confusion (planner not triggered for e.g. "what happened after the admission").
- Search MRR (55 tune queries): always BM25 0.724, always dense 0.799, rule router 0.833, NB 0.870, fine-tuned 0.845-0.852; gains over always-dense not proven.
- Overview: 8/8 planted real-conflict topics found, 0 false (small n, tune).
- Verifier: planted-fault catch rates 100% on all 8 fault types; wrong answers on hard pairs caught 0.983. Rules reader on hard pairs 0.967, pair model 0.867, NLI alone 0.433; NLI alone on letters pairs 0.413 / 0.549. NLI context change: pass rate on policy-labelled letters 0.863 -> 0.941 (ranges overlap, not proven); unverified pairs 10 -> 6 (found by reading tune errors, so optimistic).
- Part G: depth (merge MRR 0.812 at depth 5 ... 0.741 at 478; the merge never beats dense alone 0.837; depth 50 is in use, depth 10 suggested, decision pending); LSH exact-vs-approx: formula holds, matching exact needs 65% of corpus, so exact search is right at our scale; chunk size: one line per passage best; embedding models: MedEmbed-small 0.837, BGE-base 0.831, BGE-small 0.809 (MedEmbed-small beats BGE-small on paraphrase queries +0.103, proven).
- Latency (Mac): ~50 ms per topic answer, ~10 ms per pair; NLI 59-62% of time.
- Doc-type classifier: 66/66 on tune letters; without titles 0.621; a hand title rule equals it on this synthetic data.
- NOT yet measured: anything on the 50 test questions; any LLM-based RAG baseline.

## 7. Decisions he made
LSH from scratch; models MedEmbed-small vs BGE-small vs BGE-base (MiniLM only if time); NLI with context + verifier re-run; 50-question mix weighted to contradictions, scored "answer and evidence both right"; **system FROZEN for the 50 questions** (no changes to fit those results; new features evaluated separately); app = Streamlit with four screens; chat version wanted as a SECOND mode alongside the present evidence version ("separate page with a mode switch"); generative model = **Ollama (local) for reproducibility**, GPU server may host it.

## 8. Open items and next steps (suggested order)
1. He should commit/push (history question type + app edits are uncommitted unless he already did). Add `data/workspace/` to `.gitignore`.
2. **Final test run on his Mac (about 10 min):** `python scripts/build_ledger.py test --labels model --final`; `python scripts/eval_queries.py --final` for variants full, no-router, no-planner, plain-nli; `python scripts/eval_doctype.py --final`. Then paired differences, failure analysis, baselines (NLI alone / pair model alone from the same run).
3. Report (not started), slides, AI-usage declaration (add rows for any new work), study guide, refresh stale docs.
4. Small gaps: show section heading next to "ruled out" quotes in history (e.g. "nausea (ruled out): 'Nausea.'" looks wrong without it); "not in the newest letter" flag for part F missing information (e.g. P01 polyp of colon, dated 2023-11-10, absent from newer letters); wire `entities.py` into the ledger (part A NER/relations); possible "different period" class; router multi-vs-time retrain (~30 min Mac); independent review of the 60 hard-pair labels; tidy `runs/`.
5. Unverified examples to know: after the NLI fix 6 pairs stay unverified (2 relative-vs-patient, 1 P27 diabetes, 3 "Ruled out X" vs "No history of X"); T22 expected failure.

## 9. Chat version and RAG ideas (discussed, NOT built)
- A refusal he hit: "what's the medical condition of the patient P01" was refused (engine needs a topic) -> history type added.
- Chat view design agreed in principle: the model is stateless; the app sends current patient + last 4-6 turns; the model picks an engine function (tool calling: history(patient), ask_topic(patient, topic), overview(patient), plan(patient, question)) or our router picks and the model only rewrites the question and writes the reply (he has not chosen; Claude recommended tool calling with the router as backup). The reply is checked against the verified result (reject any drug/condition/date/negation not in it; fall back to the structured answer). Show the rewritten question. Safety: answer only from the letters, refuse prescribing/diagnosis questions, note data is synthetic. Log every chat (question, chosen function, result, reply). temperature 0, fixed seed, pinned model tag. No long-term memory.
- Blocker: he must paste `nvidia-smi` (and `ollama --version`) from the GPU server and say how the Mac reaches it (SSH tunnel/URL), whether to keep a small local fallback model.
- RAG ideas: (a) plain-RAG baseline on the same 50 questions (Ollama, top-k sentences, answer), scored the same way, paired against our system; honest outcomes: may lose on conflicts/multi-step, tie on lookups, or win overall (then the defense is verification/abstention). (b) "RAG proposes, our system verifies" three-way experiment (A system alone, B plain RAG, C combined) on a NEW 30-40 open-question set (not the frozen 50), measuring answered rate, correct rate, silent-wrong rate. (c) Fallback in the chat view labelled "unverified, from search only". Claude's honest note: no head-to-head vs an LLM-RAG exists yet; our fusion did not beat dense alone in the depth experiment.
- Claude's recommended priority: final test + failure analysis + report first; RAG baseline and chat view are extras, cut first if time is short.

## 10. Honest caveats for the report
Router labels for time/relation/multi are Claude's; drug-class table and hard-pair labels are Claude's; doc-type result is easy because letters carry titles; NLI context change was tuned from tune-patient errors; LSH corpora are synthetic blends; planted-fault verifier tests are automatic; test-set meaning/absent groups are Claude's (checked against the key); the 50-question wording was fixed before any run; all data is synthetic.

## 11. Schedule
Sunday 13 Dec: app + final test. Monday 14 Dec: failure analysis, report, slides, declaration, study guide. Tuesday 15 Dec: rehearsal and presentation.

## 12. FINAL TEST RESULTS (run Sun 13 Dec ~17:25, system frozen; files runs/test_queries_<variant>.json, runs/final_test_summary.json)
- Test ledger: 438 sentences, 86 candidate pairs; all 20 planted differences found among candidates (real conflict 8/8, different context 6/6, dose or use 4/4, cannot tell 2/2).
- Full system: 43/50 = 0.860 [0.76, 0.94]. Conflict 20/20 (all verified, none stopped), multi 9/10, lookup 6/6, absent 6/6, meaning 2/8 (5 refused, 1 wrong). Median 64 ms per question.
- On the 20 planted conflicts: rules reader 20/20, fine-tuned pair model alone 20/20 (ties the rules), NLI alone 8/20. Do not claim the rules beat the pair model.
- Ablations: no-router 34/50 and no-planner 34/50 (identical: the planner only runs when the router says multi, so they are one ablation); multi 0/10 without them. Full beats them on 9 questions, loses on none (sign test p about 0.004). plain-nli 43/50 = identical to full (the NLI context change made no difference on the test questions; it helped only in the earlier verifier evaluation on tune patients). Meaning group identical (2/8) in all variants: the failures come from topic finding (dictionary, BM25, meaning link), not routing.
- Failures: T22 (polyp alone not in dictionary; predicted); T32 "swollen, blocked sinuses" linked to asthma instead of chronic sinusitis (wrong, confident: key failure to discuss); T31, T33, T34, T36, T38 refused (everyday wording; safe failure; some also routed wrongly: T31 multi, T33/T34 time).
- Doc-type test (66 letters): Naive Bayes full text 66/66 (docx 16/16, html 8/8, pdf 16/16, txt 26/26); title rule 66/66; majority 24/66; title removed 39/66 = 0.591 [0.470, 0.712]; half letter 0.591. Errors without title: clinic_note mistaken for follow_up 14, referral 8, discharge 2; referral mistaken for follow_up 3.
- Caveats: multi group wording fitted to planner patterns (shows these types need the planner, not free-phrasing generalisation); 20/20 bootstrap ranges are degenerate (say: at least about 85% with 95% confidence); meaning/absent labels and router labels are Claude's.
- Reading: strong when the question names a topic, weak when a topic is described in everyday words. This measured gap is the main motivation for the chat view / RAG-proposes-system-verifies idea (section 9).
