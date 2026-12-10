import docx
import pytest

from gegenprobe.loading import load_document

LAB = [["Test", "2024", "2026"], ["HbA1c", "6.1", "7.4"]]
LABELLED = "Test: HbA1c | 2024: 6.1 | 2026: 7.4"


def from_html(tmp_path, body):
    f = tmp_path / "a.html"
    f.write_text(body)
    return [p.text for p in load_document(f)]


def html_table(rows, tag="td"):
    return "<table>" + "".join(
        "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>" for row in rows
    ) + "</table>"


def from_docx(tmp_path, rows):
    d = docx.Document()
    table = d.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.rows[r].cells[c].text = value
    f = tmp_path / "a.docx"
    d.save(str(f))
    return [p.text for p in load_document(f)]


def test_html_lab_values_keep_their_column_heading(tmp_path):
    assert from_html(tmp_path, html_table(LAB)) == [LABELLED]


def test_docx_lab_values_keep_their_column_heading(tmp_path):
    assert from_docx(tmp_path, LAB) == [LABELLED]


def test_marked_two_column_heading_is_used(tmp_path):
    body = "<table><tr><th>Drug</th><th>Dose</th></tr><tr><td>Metformin</td><td>500 mg</td></tr></table>"
    assert from_html(tmp_path, body) == ["Drug: Metformin | Dose: 500 mg"]


def test_unmarked_two_column_list_is_left_alone(tmp_path):
    rows = [["Blood group", "O+"], ["Height", "180 cm"]]
    assert from_html(tmp_path, html_table(rows)) == ["Blood group | O+", "Height | 180 cm"]


def test_empty_value_does_not_become_a_heading(tmp_path):
    rows = [LAB[0], ["HbA1c", "6.1", ""], ["LDL", "3.0", "2.1"]]
    assert from_html(tmp_path, html_table(rows)) == [
        "Test: HbA1c | 2024: 6.1",
        "Test: LDL | 2024: 3.0 | 2026: 2.1",
    ]


def test_paragraphs_inside_cells_do_not_break_the_row(tmp_path):
    rows = [[f"<p>{c}</p>" for c in row] for row in LAB]
    assert from_html(tmp_path, html_table(rows)) == [LABELLED]


@pytest.mark.parametrize("span", ["colspan", "rowspan"])
def test_tables_with_merged_cells_are_not_labelled(tmp_path, span):
    body = (
        f"<table><tr><td>Test</td><td {span}='2'>Year</td><td>Note</td></tr>"
        "<tr><td>HbA1c</td><td>6.1</td><td>ok</td></tr></table>"
    )
    assert from_html(tmp_path, body) == ["Test | Year | Note", "HbA1c | 6.1 | ok"]


def test_row_with_a_different_width_keeps_the_heading_row(tmp_path):
    rows = [*LAB, ["Fasting sample"]]
    assert from_html(tmp_path, html_table(rows)) == [
        "Test | 2024 | 2026",
        LABELLED,
        "Fasting sample",
    ]
