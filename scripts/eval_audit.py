"""Unprompted audit of the 8 test patients: does a plain RAG find the planted differences as well as the system does?

  python scripts/eval_audit.py        (on the Mac, with Ollama open)

Both get the same patients, the same four definitions and the same scoring. The RAG is given EVERY sentence (its best case).
Home advantage to state in the report: the letters are synthetic and the system was designed around these four kinds.
Writes runs/audit.json. The prompt in audit.py must not be changed after seeing the result.
"""
import json
import time
from pathlib import Path

from gegenprobe import audit, chat, llm, readers

saved = json.load(open("runs/ledger_test_model_dictionary.json"))
claims = {r["id"]: r for r in map(json.loads, open("data/claims_test.jsonl"))}
keys = [k for k in (json.loads(p.read_text()) for p in sorted(Path("data/key").glob("P*.json"))) if k["split"] == "test"]
model = llm.Ollama()
model.timeout = 900
reads = readers.make()
ARMS = ["system: all its answers", "system: verified only", "RAG: all sentences"]
totals: dict = {arm: {} for arm in ARMS}
detail = []

for key in keys:
    pid = key["patient"]
    text_of = {s["id"]: s["text"] for d in key["documents"] for s in d["statements"]}
    planted = [{"texts": [text_of[i] for i in p["statements"]], "label": p["type"]} for p in key["plants"]]
    patient = chat.Patient(pid, saved, claims, reads)
    sentences = [c["text"] for c in patient.sentences]
    started = time.perf_counter()
    every, verified = audit.from_system(saved, claims, pid, reads)
    middle = time.perf_counter()
    try:
        rag = audit.from_llm(model, patient)
    except Exception as error:                      # a failure is a result: nothing was reported for this patient
        print(f"{pid} RAG failed: {error!r}")
        rag = []
    seconds = {"system: all its answers": middle - started, "system: verified only": middle - started, "RAG: all sentences": time.perf_counter() - middle}
    for arm, reported in zip(ARMS, (every, verified, rag)):
        result = audit.score(reported, planted, sentences)
        result["seconds"] = seconds[arm]
        for name, value in result.items():
            totals[arm][name] = totals[arm].get(name, 0) + value
        detail.append({"patient": pid, "arm": arm, "score": result, "reported": reported})
    print(f"{pid} done", flush=True)

json.dump({"model": model.model, "totals": totals, "detail": detail}, open("runs/audit.json", "w"), indent=1)
print(f"\n{'':26}{'found':>7}{'right label':>13}{'false conflicts':>17}{'other pairs':>13}{'invented quotes':>17}{'seconds':>9}")
for arm, t in totals.items():
    print(f"{arm:26}{t['found']:4}/{t['planted']:<3}{t['right_label']:9}/{t['planted']:<3}{t['false_conflicts']:14}{t['other_pairs']:13}"
          f"{t['invented_quotes']:17}{t['seconds']:9.0f}")
