"""Keep documents and passages in SQLite. New files are appended; nothing is rebuilt."""

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gegenprobe import duplicates
from gegenprobe.loading import Passage, load_document

Origin = Literal["official", "member"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    origin TEXT NOT NULL CHECK (origin IN ('official', 'member')),
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents (id),
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    heading TEXT NOT NULL DEFAULT ''
);
"""


@dataclass(frozen=True)
class AddResult:
    doc_id: int
    added: bool
    similar: tuple[str, str, float] | None = None   # (label, name of the stored letter, similarity): only for a new letter that copies one


class Store:
    def __init__(self, db_path: Path):
        self._db = sqlite3.connect(db_path)
        self._db.executescript(SCHEMA)

    def add(self, path: Path, origin: Origin) -> AddResult:
        """Add a file once. `origin` must be set by the program, never read from the file."""
        if origin not in ("official", "member"):
            raise ValueError(f"unknown origin: {origin}")
        path = Path(path)
        passages = load_document(path)  # refuses bad files before anything is written
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with self._db:  # one transaction: all of the document or none of it
            known = self._db.execute(
                "SELECT id FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
            if known:
                # An official copy raises a member upload; nothing ever lowers it.
                if origin == "official":
                    self._db.execute(
                        "UPDATE documents SET origin = 'official' WHERE id = ?", known
                    )
                return AddResult(known[0], False)
            similar = self._most_similar(passages)       # looked at before the insert, so a letter never matches itself
            doc_id = self._db.execute(
                "INSERT INTO documents (name, sha256, origin) VALUES (?, ?, ?)",
                (path.name, sha256, origin),
            ).lastrowid
            self._db.executemany(
                "INSERT INTO passages (doc_id, position, text, heading) VALUES (?, ?, ?, ?)",
                [(doc_id, p.position, p.text, p.heading) for p in passages],
            )
        return AddResult(doc_id, True, similar)

    def passages(self) -> list[tuple[int, Passage]]:
        rows = self._db.execute(
            "SELECT p.id, d.name, p.position, p.text, p.heading FROM passages p "
            "JOIN documents d ON d.id = p.doc_id ORDER BY p.id"
        )
        return [(pid, Passage(*fields)) for pid, *fields in rows]

    def origin(self, doc_id: int) -> Origin:
        row = self._db.execute(
            "SELECT origin FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return row[0]

    def _most_similar(self, passages: list[Passage]) -> tuple[str, str, float] | None:
        """The stored letter this one most resembles, if it is a near copy or an altered copy of it (it is still added)."""
        new_text = "\n".join(p.text for p in passages)
        best = None
        for name, in self._db.execute("SELECT name FROM documents ORDER BY id").fetchall():
            old_text = "\n".join(r[0] for r in self._db.execute(
                "SELECT p.text FROM passages p JOIN documents d ON d.id = p.doc_id WHERE d.name = ? ORDER BY p.position", (name,)))
            sim, same_numbers = duplicates.scores(new_text, old_text, **duplicates.BEST)
            label = duplicates.classify(sim, same_numbers)
            if label != "different" and (best is None or sim > best[2]):
                best = (label, name, sim)
        return best
