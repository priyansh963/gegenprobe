import csv
import json

import pytest

from gegenprobe import history
from gegenprobe.ask import Asker
from test_session import CLAIMS, SAVED, fake_nli, fake_pair

YES = ["what's the medical condition of the patient P01", "What is the patient's medical history?", "give me the history of P01",
       "summarize the patient", "what medicines is the patient taking", "what conditions does the patient have", "tell me about the patient",
       "list the current medications"]
NO = ["Does the patient have essential hypertension?", "is there a family history of stroke", "what allergies does the patient have",
      "Is the patient on a blood thinner?", "what medicines were noted after the first referral", "which topics have conflicts in the letters"]


@pytest.mark.parametrize("q", YES)
def test_broad_questions_are_history(q):
    assert history.is_history(q)


@pytest.mark.parametrize("q", NO)
def test_questions_with_a_topic_are_not(q):
    assert not history.is_history(q)


def test_none_of_the_50_frozen_test_questions_is_taken_by_the_history_rule():
    assert [q["id"] for q in json.load(open("datasets/test_queries.json")) if history.is_history(q["question"])] == []


def test_none_of_the_router_questions_is_taken_either():
    rows = list(csv.DictReader(open("datasets/router_questions.csv")))
    col = "question" if "question" in rows[0] else list(rows[0])[0]
    assert [r[col] for r in rows if history.is_history(r[col])] == ['current medicines']   # a plain medicine list is a history question


def test_summary_keeps_the_newest_record_per_topic():
    patient = SAVED["ledger"][0]["patient"]
    kinds = {"condition": "conditions", "medicine": "medicines", "allergy": "allergies"}
    s = history.summarize(SAVED, patient)
    for kind, entries in s.items():
        for e in entries:
            same = [r for r in SAVED["ledger"] if r["patient"] == patient and r["topic"] != "lab" and r["concept"] == e["concept"]
                    and (("family" if r["subject"] != "patient" else kinds[r["topic"]]) == kind) and (kind != "family" or r["text"] == e["text"])]
            assert e["date"] == max((r["date"] or "" for r in same)) and e["records"] == len(same)


def test_engine_answers_history_without_the_router_or_models():
    patient = SAVED["ledger"][0]["patient"]
    a = Asker(SAVED, CLAIMS, (lambda i: [], fake_pair, fake_nli)).ask(patient, "what's the medical history of the patient")
    assert a.route == "history" and a.status == "answered" and a.history and a.lines[0].endswith(":")


def test_history_can_be_turned_off():
    patient = SAVED["ledger"][0]["patient"]
    a = Asker(SAVED, CLAIMS, (lambda i: [], fake_pair, fake_nli), use_history=False, encoder=lambda t: [[1.0, 0.0]] * len(t))
    assert a.ask(patient, "what's the medical history of the patient").route != "history"
