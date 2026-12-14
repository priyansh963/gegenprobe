"""A workspace with stand-in models, so the app can be tested without torch (GEGENPROBE_ENGINE=app_stub:make)."""
import tempfile

from gegenprobe.workspace import Workspace
from test_ingest import read_all as key_read
from test_session import fake_nli, fake_pair


def make():
    def read(items):
        return [(s, p) for s, p, _ in key_read(items)]
    read.all = key_read
    ws = Workspace(tempfile.mkdtemp(), (read, fake_pair, fake_nli), typer=lambda texts: ["clinic_note" for _ in texts],
                   router=lambda q: {c: float(c == "exact") for c in ("exact", "meaning", "time", "relation", "multi")},
                   encoder=lambda texts: [[1.0, 0.0]] * len(texts))
    ws.seed(["P01", "P05"])
    return ws


def make_llm():
    def llm(system, user, schema):
        from gegenprobe import chat
        if system == chat.TRANSLATE_SYSTEM:
            return {"action": "history", "topic": "none", "drug_class": "none", "want": "medicines", "about": "patient", "rewritten": "medicines"}
        if system == chat.RAG_SYSTEM:
            return {"verdict": "list", "items": ["warfarin"], "answer": "She takes warfarin."}
        return {"sentences": "These are the recorded medicines."}
    return llm
