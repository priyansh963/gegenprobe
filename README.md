# Gegenprobe

An investigation system for a patient's letters. It finds statements that disagree, says what kind of difference
it is, quotes the sentences, and says so when it is not sure. *Gegenprobe* is German for a check made to confirm
a result.

NLP examination project, WS2026, solo. **All patients are synthetic.** Not for medical use.

## Results (synthetic data)

| Test | Result |
|---|---|
| 50 frozen questions on 8 test patients | 43 correct |
| Find every planted difference | 20 of 20 (Qwen given all sentences: 10 of 20) |
| 30 everyday-wording questions | system 13, RAG best-10 24, RAG all sentences 28 |

The reference answers of the 50 questions were not verified by a human expert.

## Setup (macOS)

Developed with Python 3.14.10.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest
```

The first run of a model downloads it from Hugging Face (`BAAI/bge-small-en-v1.5`,
`abhinand/MedEmbed-small-v0.1`, `cross-encoder/nli-deberta-v3-small`, and for comparisons
`bvanaken/clinical-assertion-negation-bert` and other embedding models).

For the chat mode, install [Ollama](https://ollama.com), start it, and run `ollama pull qwen3.5:9b`.

## Build from scratch

`data/` and the trained models are not in git. The steps below rebuild them. The order was read from the
scripts; it has not been run end to end from a clean clone. Scripts overwrite files in `runs/`, so copy that
folder first if you want to keep the reported results.

### 1. Data

Get Synthea (`master-branch-latest` jar; checksum in `docs/DATA.md`) into `data/synthea/`, then:

```bash
(cd data/synthea && java -jar synthea-with-dependencies.jar -s 42 -cs 42 -r 20261201 -p 40 -a 30-80 \
  --exporter.csv.export=true --exporter.fhir.export=false)
python scripts/make_truth.py
python scripts/make_corpus.py
python scripts/make_claims_data.py
python scripts/make_phrases.py
python scripts/make_tune_queries.py
python scripts/make_router_data.py
python scripts/build_ledger.py train --labels key
python scripts/build_ledger.py tune --labels key
python scripts/make_pair_data.py
```

A newer Synthea build can produce different patients.

### 2. Training

```bash
python scripts/train_status.py --folder data/models/status_bge_v2_s42
python scripts/train_router.py
python scripts/train_pairs.py
python scripts/train_ner.py
```

### 3. Final evaluation

```bash
python scripts/build_ledger.py tune --labels model --folder data/models/status_bge_v2_s42
python scripts/build_ledger.py test --labels model --folder data/models/status_bge_v2_s42 --final
python scripts/eval_queries.py --final
python scripts/eval_queries.py --final --variant no-router
python scripts/eval_queries.py --final --variant no-planner
python scripts/eval_queries.py --final --variant plain-nli
python scripts/eval_doctype.py --final
python scripts/eval_chat.py
python scripts/eval_audit.py
python scripts/eval_checker.py
```

### 4. Component comparisons and experiments

```bash
python scripts/compare_retrieval.py tune
python scripts/tune_bm25.py
python scripts/compare_router.py
python scripts/compare_status.py hard --folder data/models/status_bge_v2_s42
python scripts/compare_entities.py
python scripts/compare_linking.py
python scripts/compare_margin.py
python scripts/compare_reasons.py --status data/models/status_bge_v2_s42
python scripts/eval_verifier.py
python scripts/eval_duplicates.py
python scripts/eval_planner.py
python scripts/experiments_g.py depth
python scripts/experiments_g.py ann
python scripts/experiments_g.py chunk
python scripts/latency.py
```

Read the docstring of a script for its options. Some
reported numbers come from runs with other seeds or options (`--seed`, `--tag`, `--plain-nli`).

## Run the app

```bash
streamlit run app.py
```

Upload a letter, ask a question, inspect the quoted evidence, and compare retrieval strategies.

## Layout

| Path | Holds |
|---|---|
| `src/gegenprobe/` | the system |
| `scripts/` | data generation, training, evaluation |
| `tests/` | tests |
| `datasets/` | hand-written test sets and the 50 test queries with reference answers |
| `runs/` | experimental results |
| `docs/` | data provenance and AI usage declaration |
| `data/` | generated documents and models, never committed |
