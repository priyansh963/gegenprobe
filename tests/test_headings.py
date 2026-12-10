import docx

from gegenprobe.loading import load_document
from gegenprobe.store import Store


def pairs(path):
    return [(p.heading, p.text) for p in load_document(path)]


def make(tmp_path, name, text):
    f = tmp_path / name
    f.write_text(text)
    return f


def test_heading_stays_with_its_list_across_a_blank_line(tmp_path):
    f = make(tmp_path, "a.txt", "Family history:\n\nDiabetes")
    assert pairs(f) == [("Family history", "Diabetes")]


def test_heading_and_text_in_the_same_block_are_separated(tmp_path):
    f = make(tmp_path, "a.txt", "Family history:\nDiabetes")
    assert pairs(f) == [("Family history", "Diabetes")]


def test_next_heading_ends_the_previous_one(tmp_path):
    f = make(tmp_path, "a.txt", "Intro.\n\nFamily history:\nDiabetes\n\nAllergies:\nPenicillin")
    assert pairs(f) == [("", "Intro."), ("Family history", "Diabetes"), ("Allergies", "Penicillin")]


def test_label_with_value_on_one_line_is_text_not_a_heading(tmp_path):
    f = make(tmp_path, "a.txt", "Allergies: penicillin")
    assert pairs(f) == [("", "Allergies: penicillin")]


def test_heading_with_nothing_under_it_is_not_lost(tmp_path):
    f = make(tmp_path, "a.txt", "Allergies:\n\nPlan:\nReview.\n\nNo further notes:")
    assert pairs(f) == [("", "Allergies:"), ("Plan", "Review."), ("", "No further notes:")]


def test_html_subheading_keeps_its_parent(tmp_path):
    f = make(
        tmp_path,
        "a.html",
        "<h2>Family history</h2><h3>Mother</h3><p>Diabetes</p><h2>Allergies</h2><p>None</p>",
    )
    assert pairs(f) == [("Family history > Mother", "Diabetes"), ("Allergies", "None")]


def test_docx_heading_style_is_used(tmp_path):
    f = tmp_path / "a.docx"
    d = docx.Document()
    d.add_heading("Family history", level=1)
    d.add_paragraph("Diabetes")
    d.save(str(f))
    assert pairs(f) == [("Family history", "Diabetes")]


def test_store_keeps_the_heading(tmp_path):
    store = Store(tmp_path / "x.db")
    store.add(make(tmp_path, "a.txt", "Family history:\nDiabetes"), "member")
    assert [(p.heading, p.text) for _, p in store.passages()] == [("Family history", "Diabetes")]
