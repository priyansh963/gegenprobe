from gegenprobe import duplicates as d

BASE = ("The patient was admitted on the first of March with chest pain and a raised blood pressure. "
        "She takes clopidogrel 75 mg every morning and a statin at night. Her fasting glucose was 1,200 units "
        "at the first visit. The team asked for a repeat test after two weeks and a review by the cardiology nurse.")


def test_unrelated_text_is_different():
    assert d.compare(BASE, "Invoice for the delivery of forty chairs to the main office, payable within thirty days of receipt.") == "different"


def test_one_word_changed_is_near_copy():
    assert d.compare(BASE, BASE.replace("nurse", "doctor")) == "near_copy"


def test_one_number_changed_is_altered():
    assert d.compare(BASE, BASE.replace("1,200", "1,900")) == "altered_numbers"


def test_format_changes_are_ignored():
    assert d.compare(BASE, BASE.upper().replace(". ", ".\n\n")) == "near_copy"


def test_same_text_is_near_copy_and_empty_texts_do_not_crash():
    assert d.compare(BASE, BASE) == "near_copy"
    assert d.compare("", "") == "near_copy"
    assert d.compare("", BASE) == "different"


def test_estimate_is_close_to_true_jaccard():
    a, b = d.shingles(BASE), d.shingles(BASE.replace("nurse", "doctor").replace("two weeks", "ten days"))
    true = d.jaccard(a, b)
    assert abs(d.estimate(d.signature(a, 512), d.signature(b, 512)) - true) < 0.08


def test_signature_is_repeatable():
    assert d.signature(d.shingles(BASE)) == d.signature(d.shingles(BASE))


def test_shingles_short_text():
    assert d.shingles("two words") == {"two words"}


def test_by_line_ignores_reordering():
    lines = ["Paracetamol 325 mg daily.", "Clopidogrel 75 mg every morning.", "Review in two weeks by the nurse."]
    shuffled = "\n".join(reversed(lines))
    assert d.compare("\n".join(lines), shuffled, by_line=True) == "near_copy"
    assert d.compare("\n".join(lines), shuffled) == "different"          # whole-text shingles do not survive a reorder


def test_masked_numbers_keep_the_match_but_still_flag_the_change():
    assert d.compare(BASE, BASE.replace("1,200", "1,900").replace("75 mg", "150 mg"), mask_numbers=True) == "altered_numbers"
