"""A working folder of patient letters that can grow: add a letter, ask a question about it at once.

  seed()        letters that already exist (the corpus folder; their origin comes from the key)
  add_letter()  one new file: exact duplicate? near copy? what type of letter is it? what date? then the patient's claim table is
                rebuilt from that patient's letters only (ingest.build_state); other patients and the search indexes are untouched
  ask()         the same engine as scripts/answer.py (ask.Asker), run on the patient's current state
  overview()    every topic that has candidate pairs, each with its verified answers and the pairs sent to a human

The models are passed in as functions, so a test can use stand-ins. Nothing in here prints; the app and the tests read the returned values.
"""
import json
import shutil
from pathlib import Path

from gegenprobe import ingest, pipeline
from gegenprobe.ask import Answer, Asker
from gegenprobe.session import Session
from gegenprobe.store import Store


class Workspace:
    def __init__(self, root, readers, typer=None, router=None, encoder=None):
        """readers = (read, pair_reader, nli_reader) with read.all (see readers.make); typer = DocumentTypeClassifier().predict."""
        self.root = Path(root)
        (self.root / "files").mkdir(parents=True, exist_ok=True)
        self.store = Store(self.root / "store.db")
        self.readers, self.typer, self.router, self.encoder = readers, typer, router, encoder
        self._letters: dict[str, list[dict]] = {}
        self._states: dict[str, dict] = {}
        self._seeded: set[str] = set()
        self._index = self.root / "uploads.json"
        self._restore()

    # ---- letters
    def _restore(self):
        """Uploads of an earlier run come back (their files are kept under root/files)."""
        if self._index.exists():
            for patient, items in json.loads(self._index.read_text()).items():
                for item in items:
                    if Path(item["path"]).exists():
                        self._remember(patient, Path(item["path"]), item["origin"], saved=False)

    def _remember(self, patient, path, origin, saved=True, upload=True):
        self._letters.setdefault(patient, []).append({"file": path.name, "path": path, "origin": origin, "upload": upload})
        self._states.pop(patient, None)

    def _save_uploads(self):
        out = {}
        for patient, items in self._letters.items():
            out[patient] = [{"path": str(i["path"]), "origin": i["origin"]} for i in items if i["upload"]]
        self._index.write_text(json.dumps(out, indent=1))

    def seed(self, patients, corpus="data/corpus", key="data/key"):
        """Letters that already exist. Their origin (official / member) comes from the key; the store is told about them too."""
        for patient in patients:
            if patient in self._seeded:
                continue
            self._seeded.add(patient)
            info = json.loads((Path(key) / f"{patient}.json").read_text())
            for d in info["documents"]:
                path = Path(corpus) / patient / d["file"]
                self.store.add(path, d["origin"])
                self._remember(patient, path, d["origin"], upload=False)

    def patients(self) -> list[str]:
        return sorted(self._letters)

    def add_letter(self, patient: str, source, origin: str = "member") -> dict:
        """Add a file for a patient. Returns what happened, for the screen."""
        source = Path(source)
        result = self.store.add(source, origin)          # refuses unreadable files before anything is kept
        out = {"file": source.name, "added": result.added, "similar": result.similar, "type": None, "date": None}
        if not result.added:
            return out
        folder = self.root / "files" / patient
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / source.name
        n = 1
        while target.exists():
            target = folder / f"{source.stem}_{n}{source.suffix}"
            n += 1
        shutil.copyfile(source, target)
        self._remember(patient, target, origin)
        self._save_uploads()
        info = next(l for l in self.state(patient)["letters"] if l["file"] == target.name)
        out.update(file=target.name, type=info["type"], date=info["date"], claims=info["claims"])
        return out

    def letters(self, patient: str) -> list[dict]:
        return self.state(patient)["letters"]

    # ---- the patient's current state
    def state(self, patient: str) -> dict:
        if patient not in self._states:
            self._states[patient] = ingest.build_state(patient, self._letters[patient], self.readers[0].all, self.typer)
        return self._states[patient]

    def _asker(self, patient, router=True, **kw) -> Asker:
        s = self.state(patient)
        return Asker(s["saved"], s["claims"], self.readers, router=self.router if router else None, encoder=self.encoder,
                     evidence=s["evidence"], **kw)

    def ask(self, patient: str, question: str, force_plan: bool = False, log=None, **kw) -> Answer:
        return self._asker(patient, log=log, show=log, **kw).ask(patient, question, force_plan)

    def overview(self, patient: str) -> list[dict]:
        """Every topic with candidate pairs: [{'topic', 'records': [...]}]. A record has the pair, the answer and the verifier's verdict."""
        s = self.state(patient)
        session = Session(s["saved"], s["claims"], patient, *self.readers, evidence=s["evidence"])
        topics = sorted({r["concept"] for r in s["saved"]["ledger"] if r["topic"] in ("condition", "medicine")})
        out = []
        for concept, allergy in [(t, False) for t in topics] + [(None, True)]:
            if pipeline.select_pairs(s["saved"], patient, concept, allergy):
                done = session.answer_topic(concept, allergy=allergy)
                out.append({"topic": "allergy" if allergy else concept, "records": done["records"]})
        return out
