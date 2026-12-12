from gegenprobe import docmeta as d


def test_to_iso_checks_the_calendar():
    assert d.to_iso(25, 6, 2022, "dmy") == "2022-06-25"
    assert d.to_iso(6, 25, 2022, "mdy") == "2022-06-25"
    assert d.to_iso(25, 6, 2022, "mdy") is None       # month 25 does not exist
    assert d.to_iso(29, 2, 2023, "dmy") is None       # not a leap year
    assert d.to_iso(29, 2, 2024, "dmy") == "2024-02-29"


def test_dots_mean_day_first():
    out = d.resolve_patient({"a": "Date of birth: 03.06.1974\nDate: 05.08.2025"})["a"]
    assert (out["date"], out["dob"], out["how"]) == ("2025-08-05", "1974-06-03", "dots mean day first")


def test_a_number_above_twelve_settles_the_order():
    uk = d.resolve_patient({"a": "Date of birth: 14/07/1963\nDate: 07/04/2026"})["a"]
    us = d.resolve_patient({"a": "Date of birth: 07/14/1963\nDate: 07/04/2026"})["a"]
    assert (uk["date"], uk["dob"]) == ("2026-04-07", "1963-07-14")
    assert (us["date"], us["dob"]) == ("2026-07-04", "1963-07-14")


def test_the_birth_date_settles_a_letter_whose_own_date_is_ambiguous():
    clear = "Date of birth: 03.06.1974\nDate: 05.08.2025"          # 3 June 1974
    unclear = "Date of birth: 06/03/1974\nDate: 06/05/2025"        # only the US reading gives 3 June 1974
    out = d.resolve_patient({"clear": clear, "unclear": unclear})["unclear"]
    assert out["order"] == "mdy" and out["date"] == "2025-06-05"
    assert out["how"] == "birth date matches the clear letters"


def test_nothing_to_go_on_is_marked_as_a_guess():
    out = d.resolve_patient({"a": "Date of birth: 10/10/1977\nDate: 08/04/2023"})["a"]
    assert out["how"] == "guess" and out["date"] == "2023-04-08"


def test_a_letter_without_a_date_has_none():
    out = d.resolve_patient({"a": "Medicine list\nDate of birth: 14.07.1963"})["a"]
    assert out["date"] is None and out["dob"] == "1963-07-14"
