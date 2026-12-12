"""Training pairs in many wordings, so a pair model learns what makes two claims conflict, and not one sentence shape.

Each side is a sentence from the varied-wording templates in phrasing.py (patient and relative frames) or a dose frame.
The label comes from the approved policy applied to the status, subject and dose each side is KNOWN to have.
Whole frames are held out: pairs built from them are never trained on and are used to pick the best epoch.
The hand-written hard pairs (datasets/hard_pairs.csv) use other wordings; a test checks that no sentence is shared.
"""
import random

from gegenprobe import ledger as ledger_mod, phrasing, reasons

DRUGS = ["metformin", "simvastatin", "ramipril", "amlodipine", "omeprazole", "sertraline", "warfarin", "aspirin",
         "levothyroxine", "atenolol", "gabapentin", "naproxen"]
AMOUNTS = ["5 mg", "10 mg", "20 mg", "40 mg", "50 mg", "75 mg", "100 mg", "250 mg", "500 mg", "850 mg", "1000 mg"]
FREQS = ["", "", " once daily", " twice daily", " at night"]
DOSE_FRAMES = ["{d} {v}.", "Takes {d}, {v}.", "On {d} {v}.", "{d}: {v}.", "Prescribed {d} {v}.", "{d} {v} as before.",
               "Continues {d} {v}.", "{d} ({v}).", "Regular {d} {v}.", "{d} - {v}."]


def _cap(text):
    return text[0].upper() + text[1:]


def _frames():
    patient = {s: [f for f, st, _ in phrasing.PATIENT if st == s] for s in ("present", "denied")}
    relative = {s: [f for f, st, _ in phrasing.RELATIVE if st == s] for s in ("present", "denied")}
    return patient, relative


def _split(items, held, rng):
    return [i for i in items if i not in held], [i for i in items if i in held]


def _date(rng):
    return f"{rng.randint(2022, 2026)}-{rng.randint(1, 12):02}-{rng.randint(1, 28):02}"


def _claim(text, status, subject, rng, date=True):
    return {"text": _cap(text), "heading": "", "lead": "", "status": status, "subject": subject,
            "value": ledger_mod.extract_value(text), "date": _date(rng) if date else "", "origin": rng.choice(["official", "member"])}


def _order(a, b):
    """Earlier letter first, undated last, as the ledger does."""
    first, second = sorted((a, b), key=lambda c: (not c["date"], c["date"]))
    return first, second


def _make(kind, pools, rng):
    """One pair of the given shape. kind: conflict, context, dose, same, same_dose."""
    patient, relative, doses = pools
    concept = rng.choice(phrasing.CONCEPTS)
    rel = rng.choice(phrasing.RELATIVES)
    if kind == "conflict":
        fa, fb = rng.choice(patient["present"]), rng.choice(patient["denied"])
        if rng.random() < .5:
            fa, fb = fb, fa
        sides = [(fa, concept, None), (fb, concept, None)]
        subjects = ["patient", "patient"]
    elif kind == "context":
        pf = rng.choice(patient["present"] + patient["denied"])
        rf = rng.choice(relative["present"] + relative["denied"])
        sides = [(pf, concept, None), (rf, concept, rel)]
        subjects = ["patient", "relative"]
        if rng.random() < .5:
            sides.reverse(); subjects.reverse()
    elif kind == "same":
        status = rng.choice(["present", "denied"])
        pool = patient[status]
        fa, fb = rng.sample(pool, 2) if len(pool) > 1 else (pool[0], pool[0])
        sides = [(fa, concept, None), (fb, concept, None)]
        subjects = ["patient", "patient"]
    else:                                    # dose or same_dose
        drug = rng.choice(DRUGS)
        v1 = rng.choice(AMOUNTS) + rng.choice(FREQS)
        v2 = v1 if kind == "same_dose" else rng.choice([a + f for a in AMOUNTS for f in FREQS])
        while kind == "dose" and ledger_mod.extract_value(v2) == ledger_mod.extract_value(v1):
            v2 = rng.choice(AMOUNTS) + rng.choice(FREQS)
        fa, fb = rng.sample(doses, 2) if len(doses) > 1 else (doses[0], doses[0])
        return [(fa, dict(d=drug, v=v1)), (fb, dict(d=drug, v=v2))], ["patient", "patient"], ["present", "present"], concept
    statuses = []
    for frame, _, _ in sides:
        is_rel = frame in phrasing_relative_frames()
        statuses.append(frame_status(frame))
    return sides, subjects, statuses, concept


_REL = {}


def phrasing_relative_frames():
    if not _REL:
        _REL.update({f: s for f, s, _ in phrasing.RELATIVE})
    return _REL


_STAT = {}


def frame_status(frame):
    if not _STAT:
        _STAT.update({f: s for f, s, _ in phrasing.PATIENT})
        _STAT.update({f: s for f, s, _ in phrasing.RELATIVE})
    return _STAT[frame]


def _build_pair(kind, pools, rng, undated=False, source="synthetic"):
    sides, subjects, statuses, concept = _make(kind, pools, rng)
    claims, frames = [], []
    for (frame, extra, *_), subject, status in zip(sides, subjects, statuses):
        if isinstance(extra, dict):                                   # dose frame
            text = frame.format(**extra)
        elif frame in phrasing_relative_frames():
            text = frame.format(c=extra, r=_rel_of(sides, frame, rng))
        else:
            text = frame.format(c=extra)
        claims.append(_claim(text, status, subject, rng))
        frames.append(frame)
    if undated:
        claims[rng.randrange(2)]["date"] = ""
    a, b = _order(*claims)
    label = reasons.policy(a, b)
    return {"id": f"syn{rng.randrange(10**9)}", "label": label, "source": source, "a": a, "b": b, "frames": sorted(frames)}


def _rel_of(sides, frame, rng):
    return rng.choice(phrasing.RELATIVES)


def build(seed: int = 11, per_kind: int = 260) -> tuple[list[dict], list[dict]]:
    """(training pairs, held-out pairs). Held-out pairs use only frames never seen in training."""
    rng = random.Random(seed)
    patient, relative = _frames()
    held = set()
    for group in (patient["present"], patient["denied"], relative["present"], relative["denied"], DOSE_FRAMES):
        frames = sorted(group)                                    # hold out about a fifth of each group, never all or none
        held |= set(rng.sample(frames, min(len(frames) - 1, max(1, round(len(frames) * 0.2)))))

    def pools(use_held):
        keep = (lambda fs: [f for f in fs if f in held]) if use_held else (lambda fs: [f for f in fs if f not in held])
        p = {s: keep(v) for s, v in patient.items()}
        r = {s: keep(v) for s, v in relative.items()}
        d = keep(DOSE_FRAMES)
        return p, r, d

    def make(use_held, n):
        pl = pools(use_held)
        if not (pl[0]["present"] and pl[0]["denied"] and pl[1]["present"] and pl[1]["denied"] and len(pl[2]) >= 1):
            return []
        rows = []
        for kind in ("conflict", "context", "dose", "same", "same_dose"):
            for _ in range(n):
                rows.append(_build_pair(kind, pl, rng))
        for kind in ("conflict", "context", "dose"):             # cannot tell: any shape with one date missing
            for _ in range(n * 2 // 3):
                rows.append(_build_pair(kind, pl, rng, undated=True))
        return rows

    train = make(False, per_kind)
    held_rows = make(True, max(12, per_kind // 4))
    return train, held_rows
