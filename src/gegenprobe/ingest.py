"""Turn one patient's letters into what the answer engine needs: claims, the ledger of claims, the candidate pairs, the evidence.

This is the path a NEW letter takes. Nothing here is precomputed: the sentences of every letter are read, labelled by the models
(present / denied / suspected, patient / relative, now / past), linked to concepts, and put in the ledger. The work is per patient,
so adding one letter redoes only that patient's few hundred sentences (milliseconds without the models, a second with them), never
the other patients and never the search indexes (the store appends passages and only the new ones are indexed).
"""
from pathlib import Path

from gegenprobe import claims as claims_mod, concepts, docmeta, doctype, ledger as ledger_mod

KIND_OF = {name: kind for name, (kind, _) in concepts.CONCEPTS.items()}


def build_state(patient: str, letters: list[dict], read_all, typer=None) -> dict:
    """letters: [{'file': name, 'path': Path, 'origin': 'official' | 'member'}].
    read_all: function(list of {text, heading, lead}) -> list of (status, subject, time).
    typer: function(text) -> document type (doctype.DocumentTypeClassifier().predict); None leaves the type 'unknown'."""
    texts = {l["file"]: doctype.text_of(l["path"]) for l in letters}
    resolved = docmeta.resolve_patient(texts)
    meta = {l["file"]: {"date": resolved[l["file"]]["date"], "origin": l["origin"]} for l in letters}
    kinds = {f: (typer([t])[0] if typer else "unknown") for f, t in texts.items()}
    rows = []
    for l in letters:
        for sentence in claims_mod.document_sentences(l["path"]):
            rows.append({**sentence, "id": f"{patient}-n{len(rows) + 1:04}", "patient": patient, "file": l["file"], "doc_type": kinds[l["file"]]})
    if rows:
        for row, (status, subject, time) in zip(rows, read_all([{k: r[k] for k in ("text", "heading", "lead")} for r in rows])):
            row["status"], row["subject"], row["time"] = status, subject, time
    found = [concepts.link_dictionary(r["text"]) for r in rows]
    ledger = ledger_mod.build_ledger(rows, found, KIND_OF, meta)
    pairs = ledger_mod.candidate_pairs(ledger)
    claims = {r["id"]: r for r in rows}
    return {"saved": {"ledger": ledger, "pairs": pairs}, "claims": claims,
            "evidence": {"text": texts, "claims": claims, "meta": meta},
            "letters": [{"file": l["file"], "type": kinds[l["file"]], "date": meta[l["file"]]["date"], "origin": l["origin"],
                         "sentences": sum(r["file"] == l["file"] for r in rows), "claims": sum(r["file"] == l["file"] for r in ledger)}
                        for l in letters]}
