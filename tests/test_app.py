import os
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

os.environ["GEGENPROBE_ENGINE"] = "app_stub:make"
sys.path.insert(0, "tests")


def run():
    return AppTest.from_file("../app.py", default_timeout=60).run()


def test_version_2_is_a_chat_that_answers_from_the_system(tmp_path):
    os.environ["GEGENPROBE_LLM_STUB"] = "app_stub:make_llm"
    os.environ["GEGENPROBE_CHAT_LOG"] = str(tmp_path / "log.jsonl")
    at = run()
    at.sidebar.radio[0].set_value("2: chat").run()
    assert not at.exception and len(at.tabs) == 0
    at.chat_input[0].set_value("what is she taking?").run()
    assert not at.exception
    assert any("local language model" in c.value for c in at.caption)
    assert (tmp_path / "log.jsonl").exists()


def test_app_starts_and_lists_patients():
    at = run()
    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["P01", "P05"]
    assert len(at.tabs) == 6


def test_asking_a_question_shows_the_answer_and_evidence():
    at = run()
    at.text_input[0].set_value("does the patient have essential hypertension").run()
    ask = [b for b in at.button if b.label == "Ask"][0]
    ask.click().run()
    assert not at.exception
    assert any("YES" in i.value for i in at.info)
    assert any("pair" in e.label for e in at.expander)


def test_overview_tab_lists_the_allergy_conflict():
    at = run()
    [b for b in at.button if b.label == "Check all topics"][0].click().run()
    assert not at.exception
    assert any("allergy" in str(df.value) for df in at.dataframe)


def test_an_advice_question_in_the_chat_shows_the_fixed_message(tmp_path):
    os.environ["GEGENPROBE_LLM_STUB"] = "app_stub:make_llm"
    os.environ["GEGENPROBE_CHAT_LOG"] = str(tmp_path / "log.jsonl")
    at = run()
    at.sidebar.radio[0].set_value("2: chat").run()
    at.chat_input[0].set_value("what should I prescribe?").run()
    assert not at.exception
    assert any("Fixed message" in c.value for c in at.caption)
