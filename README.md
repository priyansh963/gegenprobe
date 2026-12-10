# Gegenprobe

An investigation system for documents that never presents an unconfirmed claim as fact.
*Gegenprobe* is German for a check made to confirm a result.

NLP examination project, WS2026. Solo.

**Status:** skeleton only. Nothing is built or measured yet.

## Setup (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

| Path | Holds |
|---|---|
| `src/gegenprobe/` | the code |
| `tests/` | tests |
| `data/` | local documents, never committed |
| `docs/` | build plan, AI usage log |
