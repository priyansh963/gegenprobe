import os
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

os.environ["GEGENPROBE_ENGINE"] = "app_stub:make"
sys.path.insert(0, "tests")


def run():
    return AppTest.from_file("../app.py", default_timeout=60).run()


def test_app_starts_and_lists_patients():
    at = run()
    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["P01", "P05"]
    assert len(at.tabs) == 4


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
