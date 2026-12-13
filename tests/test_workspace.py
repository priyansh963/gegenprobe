import json
import shutil
from pathlib import Path

import pytest

from gegenprobe.workspace import Workspace
from test_ingest import read_all as key_read
from test_session import fake_nli, fake_pair


def reader():
    def read(items):
        return [(s, p) for s, p, _ in key_read(items)]
    read.all = key_read
    return read, fake_pair, fake_nli


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path / "ws", reader(), typer=lambda texts: ["clinic_note" for _ in texts], router=None,
                  encoder=lambda texts: [[1.0, 0.0]] * len(texts))
    w.seed(["P01"])
    return w


def test_seeded_patient_can_be_asked(ws):
    ans = ws.ask("P01", "does the patient have essential hypertension")
    assert ans.status == "answered" and ans.lines[0].startswith("YES")


def test_overview_finds_the_planted_allergy_conflict_verified(ws):
    topics = {x["topic"]: x["records"] for x in ws.overview("P01")}
    assert "allergy" in topics
    assert any(r["answer"] == "real conflict" and r["check"]["verdict"] == "verified" for r in topics["allergy"])


def test_upload_is_added_once_and_the_same_file_again_is_refused(ws, tmp_path):
    letter = tmp_path / "new_letter.txt"
    letter.write_text("Clinic note Patient: Chester Aufderhar (P01) Date of birth: 14/07/1963 Date: 02/03/2027\nHypertension.\nNo history of tuberculosis.\n")
    first = ws.add_letter("P01", letter, "member")
    assert first["added"] and first["type"] == "clinic_note" and first["date"] == "2027-03-02"
    second = ws.add_letter("P01", letter, "member")
    assert second["added"] is False
    assert sum(1 for l in ws.letters("P01") if l["file"] == "new_letter.txt") == 1


def test_a_new_letter_changes_the_answer_at_once(ws, tmp_path):
    before = ws.ask("P01", "does the patient have essential hypertension").lines[0]
    letter = tmp_path / "later_note.txt"
    letter.write_text("Clinic note Patient: Chester Aufderhar (P01) Date of birth: 14/07/1963 Date: 02/03/2027\nProblems:\nHypertension.\n")
    ws.add_letter("P01", letter, "member")
    after = ws.ask("P01", "does the patient have essential hypertension").lines[0]
    assert before != after and "2027-03-02" in after


def test_a_near_copy_is_added_but_flagged(ws, tmp_path):
    src = Path("data/corpus/P01/P01_03_clinic_note.txt")
    copy = tmp_path / "rescan.txt"
    copy.write_text(src.read_text().replace("12/21/2023", "12/28/2023"))
    got = ws.add_letter("P01", copy, "member")
    assert got["added"] and got["similar"] is not None


def test_uploads_survive_a_restart(ws, tmp_path):
    letter = tmp_path / "keep_me.txt"
    letter.write_text("Clinic note Patient: Chester Aufderhar (P01) Date of birth: 14/07/1963 Date: 02/03/2027\nOsteoporosis.\n")
    ws.add_letter("P01", letter, "member")
    again = Workspace(ws.root, reader(), typer=lambda t: ["clinic_note" for _ in t])
    assert "keep_me.txt" in {l["file"] for l in again._letters.get("P01", [])}


def test_a_patient_with_restored_uploads_is_still_seeded(ws, tmp_path):
    letter = tmp_path / "up.txt"
    letter.write_text("Clinic note Patient: Chester Aufderhar (P01) Date of birth: 14/07/1963 Date: 02/03/2027\nOsteoporosis.\n")
    ws.add_letter("P01", letter, "member")
    again = Workspace(ws.root, reader(), typer=lambda t: ["clinic_note" for _ in t])
    again.seed(["P01"])
    files = {l["file"] for l in again.letters("P01")}
    assert "up.txt" in files and "P01_01_discharge.pdf" in files
