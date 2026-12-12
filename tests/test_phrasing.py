import re

from gegenprobe import claims, phrasing


def test_templates_avoid_every_hard_set_cue():
    frames = [f for f, *_ in phrasing.PATIENT + phrasing.RELATIVE]
    frames += [h + " " + l for h, l, *_ in phrasing.CONTEXT]
    for frame in frames:
        for cue in phrasing.HARD_CUES:
            assert cue not in frame.lower(), (frame, cue)


def test_no_template_equals_a_hard_set_sentence_frame():
    hard, _ = claims.load_hard_set()
    hard_frames = set()
    for e in hard:
        text = e["text"].lower()
        for target in re.split(r"[;]", e["target"].lower()):
            text = text.replace(target.strip(), "{c}")
        hard_frames.add(text)
    for frame, *_ in phrasing.PATIENT + phrasing.RELATIVE:
        assert frame.lower().replace("{r}", "x") not in hard_frames, frame


def test_build_phrases_is_deterministic_labelled_and_unique():
    a, b = phrasing.build_phrases(), phrasing.build_phrases()
    assert a == b and len(a) > 300
    assert {r["status"] for r in a} == set(claims.STATUSES)
    assert {r["subject"] for r in a} == set(claims.SUBJECTS)
    assert {r["time"] for r in a} == set(claims.TIMES)
    assert len({(r["text"].lower(), r["heading"], r["lead"]) for r in a}) == len(a)
    assert all("{" not in r["text"] for r in a)
