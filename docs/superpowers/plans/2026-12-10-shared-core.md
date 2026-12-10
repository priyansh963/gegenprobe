# Shared Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load documents, add them incrementally, spot copies, search them two ways, label trust and score retrieval, for the patient records domain.

**Architecture:** Documents become passages stored in SQLite. Search methods read passages and return ranked ids. Trust labels are plain rules outside any model.

**Tech Stack:** Python 3.10+, SQLite (standard library), pypdf, python-docx, beautifulsoup4, sentence-transformers, pytest.

**Spec:** https://claude.ai/artifact/BTUyzPxSwAzP8fi3U76cxA (patient records; approved by the professor on 2026-12-10). The finance design is not being built.

## Global Constraints
- Everything runs locally on a MacBook Air M5, 24 GB.
- Never commit `.env` files or anything under `data/`.
- No language model decides a trust label.
- A new document is appended; nothing is rebuilt.
- Every passage keeps its source file and position.
- No reported number without a saved run file.

## Review Focus
1. Scanned PDF with no text layer: rejected with a clear message (Task 1).
2. Empty or unsupported file: rejected, store unchanged (Task 1).
3. Same file uploaded twice: one document, no duplicate passages (Task 2).
4. Query with no known word: empty result, no crash (Task 4).
5. Copy with one changed number: flagged as altered, not as a plain copy (Task 3).

---

### Task 1: Load documents
**Files:** Create `src/gegenprobe/loading.py`; Test `tests/test_loading.py`. Add pypdf, python-docx, beautifulsoup4 to `pyproject.toml`.
**Produces:** `Passage(source: str, position: int, text: str)`; `load_document(path: Path, max_bytes: int = 20_000_000) -> list[Passage]`; `LoadError(ValueError)`.
- [x] Tests: `.txt`, `.html`, `.docx`, `.pdf` each return the planted sentence; HTML script text is absent; a line containing `SYNTHETIC TEST` is absent; empty file, `.exe`, oversize file and text-less PDF raise `LoadError`.
- [x] Run `pytest tests/test_loading.py`: FAIL.
- [x] Implement. One passage per paragraph; chunk size becomes an experiment later.
- [x] Run: PASS. Commit.

### Task 2: Store and add incrementally
**Files:** Create `src/gegenprobe/store.py`; Test `tests/test_store.py`.
**Consumes:** `load_document`.
**Produces:** `Store(db_path)`; `add(path: Path, origin: Literal["official","member"]) -> AddResult(doc_id: int, added: bool)`; `passages() -> list[tuple[int, Passage]]`.
- [x] Tests: same bytes twice gives `added is False` and the same `doc_id`; a second file keeps earlier passage ids unchanged; a failed load leaves the count unchanged.
- [x] FAIL, implement with SHA-256 of the file bytes, PASS, commit.

### Task 3: Near-copies and altered copies
**Files:** Create `src/gegenprobe/duplicates.py`; Test `tests/test_duplicates.py`.
**Produces:** `compare(a: str, b: str, threshold: float = 0.8) -> Literal["different","near_copy","altered_numbers"]`.
- [ ] Tests on one 60-word text: unrelated text is `different`; one word changed is `near_copy`; `1,200` changed to `1,900` is `altered_numbers`.
- [ ] FAIL, implement MinHash over 3-word shingles (from scratch, 128 hashes) plus a number-list comparison, PASS, commit.

### Task 4: BM25 from scratch
**Files:** Create `src/gegenprobe/bm25.py`; Test `tests/test_bm25.py`.
**Produces:** `tokenize(text: str) -> list[str]`; `BM25(k1=1.2, b=0.75)`; `add(pid: int, text: str)`; `search(query: str, k: int = 5) -> list[tuple[int, float]]`.
IDF is `ln(1 + (N - df + 0.5) / (df + 0.5))`, so it is never negative.
- [ ] Tests: one document `"alpha beta"`, query `alpha`, score equals `ln(4/3)` within 1e-9; a rare word outranks a common one; numbers such as `10-K` and `3.5` survive tokenising; unknown query returns `[]`; a passage added after a search is found.
- [ ] FAIL, implement, PASS, commit.

### Task 5: Meaning-based search and fusion
**Files:** Create `src/gegenprobe/dense.py`, `src/gegenprobe/fusion.py`; Tests `tests/test_dense.py`, `tests/test_fusion.py`.
**Produces:** `Dense(encode: Callable[[list[str]], ndarray])` with the same `add` and `search` as `BM25`; `rrf(rankings: list[list[int]], k: int = 60) -> list[int]`.
- [ ] Tests with a fake encoder (no download): nearest vector first; `rrf([[1,2,3],[3,1,2]])` equals `[1,3,2]`.
- [ ] FAIL, implement exact cosine search, PASS, commit. MiniLM, BGE-small and E5-small are compared in Task 7.

### Task 6: Trust labels
**Files:** Create `src/gegenprobe/trust.py`; Test `tests/test_trust.py`.
**Produces:** `Label` enum; `trust_label(trusted: bool, agreement: Literal["agrees","conflicts","no_match"]) -> Label`. `trusted` means official fetch or reviewer-approved.
- [ ] Tests, all six cases: trusted+agrees `CONFIRMED`; trusted+no_match `CONFIRMED`; trusted+conflicts `CONFLICT`; member+agrees `MATCHES_UNREVIEWED`; member+conflicts `SUSPICIOUS`; member+no_match `UNCONFIRMED`.
- [ ] FAIL, implement, PASS, commit.

### Task 7: Scoring and first comparison
**Files:** Create `src/gegenprobe/metrics.py`, `scripts/compare_retrieval.py`; Test `tests/test_metrics.py`.
**Produces:** `recall_at_k(ranked, relevant: set[int], k) -> float`; `mrr(ranked, relevant) -> float`; `ndcg_at_k(ranked, relevant, k) -> float`. Script writes `runs/<timestamp>.json`.
- [ ] Tests: ranked `[3,1,2]`, relevant `{1}`: recall@1 = 0, recall@2 = 1, MRR = 0.5, nDCG@3 = `1/log2(3)`.
- [ ] FAIL, implement, PASS, commit.
- [ ] Run BM25, three embedding models and fusion on tuning questions once the data exists.

---

## Decided for later: status classifier with context (not built yet)

Decision (Priyansh, 2026-12-10): leave nested TXT/PDF headings as they are in the loader and let a
BERT-family classifier read the neighbouring lines. Hypothesis until measured.

Inputs to compare:
1. sentence only (baseline)
2. heading + sentence
3. 1 previous passage + heading + sentence
4. 3 previous passages + heading + sentence

Also compare against medSpaCy rules and a ready-made assertion model (licence to be checked).
Training and test data must include nested headings such as `Ruled out:` / `Cardiac:` / `Infarction`.
Fallback if it fails: nest consecutive headings in `loading.py`.
