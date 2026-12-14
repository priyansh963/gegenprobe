from gegenprobe import audit

SENTENCES = ["No history of asthma.", "Mother had asthma.", "Aspirin 81 mg.", "Aspirin 243 mg."]
PLANTED = [{"texts": ["Mother had asthma.", "No history of asthma."], "label": "different context"},
           {"texts": ["Aspirin 81 mg.", "Aspirin 243 mg."], "label": "cannot tell"}]


def pair(a, b, label):
    return {"a": a, "b": b, "label": label}


def test_quotes_with_extra_heading_still_match_and_repeats_count_once():
    one = pair("Family history: Mother had asthma.", "No history of asthma", "different context")
    s = audit.score([one, one], PLANTED, SENTENCES)
    assert (s["found"], s["right_label"], s["other_pairs"], s["invented_quotes"]) == (1, 1, 0, 0)


def test_a_wrong_label_a_false_conflict_and_an_invented_quote_are_counted():
    s = audit.score([pair("Aspirin 81 mg.", "Aspirin 243 mg.", "real conflict"), pair("Takes warfarin.", "Aspirin 81 mg.", "real conflict")],
                    PLANTED, SENTENCES)
    assert (s["found"], s["right_label"], s["false_conflicts"], s["invented_quotes"]) == (1, 0, 1, 1)
