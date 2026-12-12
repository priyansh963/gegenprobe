"""Training sentences for the entity tagger in many wordings, so it learns where entities sit and not only the
generator's six sentence shapes. Frames are written with entity markup; slots are filled from word lists.
Some drugs and conditions are NOT in the concept dictionary on purpose, so the tagger cannot lean on it.
The hard set (datasets/hard_entities.txt) uses different frames and different unknown words; a test checks both.
"""
import random

from gegenprobe import concepts, entities

FRAMES = [
    "Prescribed [DRUG {d}] at [DOSE {dose}].", "[DRUG {d}] [DOSE {dose}] taken in the evening.",
    "Regular medication: [DRUG {d}] [DOSE {dose}].", "Switched to [DRUG {d}] [DOSE {dose}] last month.",
    "Repeat prescription for [DRUG {d}], [DOSE {dose}].",
    "[RELATIVE {r}] was found to have [CONDITION {c}].", "[RELATIVE {r}] is living with [CONDITION {c}].",
    "[CONDITION {c}] runs in the family: [RELATIVE {r}].", "[RELATIVE {r}] developed [CONDITION {c}] in later life.",
    "[DRUG {d}] gave her a [REACTION {rx}].", "Intolerant of [DRUG {d}] ([REACTION {rx}]).",
    "Stopped [DRUG {d}] because of [REACTION {rx}].",
    "[LAB {lab}]: [VALUE {v}] ([DATE {date}]).", "[LAB {lab}] measured [VALUE {v}] at the visit of [DATE {date}].",
    "Impression: [CONDITION {c}].", "Known [CONDITION {c}] and [CONDITION {c2}].",
    "Seen on [DATE {date}] because of [CONDITION {c}].", "Referred on [DATE {date}].",
    "Sees the doctor about [CONDITION {c}].", "Medication list: [DRUG {d}] and [DRUG {d2}].",
    "Recurrent [CONDITION {c}] this winter.", "Treatment for [CONDITION {c}] continues.",
    "[LAB {lab}] was repeated, [VALUE {v}].", "Letter dated [DATE {date}].",
]
DRUGS = [n for n, (k, _) in concepts.CONCEPTS.items() if k == "medicine"] + \
    ["bisoprolol", "omeprazole", "furosemide", "sertraline", "levothyroxine", "gabapentin"]
CONDITIONS = [n for n, (k, _) in concepts.CONCEPTS.items() if k in ("condition", "symptom") and len(n) < 30] + \
    ["bronchitis", "anxiety", "migraine", "psoriasis", "appendicitis", "hepatitis", "sinus infection", "kidney stones", "glaucoma", "depression"]
REACTIONS = ["swelling", "itching", "vomiting", "wheezing", "dizziness", "rash", "nausea", "headache"]
RELATIVES = ["mother", "father", "brother", "sister", "grandmother", "uncle", "aunt", "cousin"]
LABS = [n for n, (k, _) in concepts.CONCEPTS.items() if k == "lab"]
DOSES = ["5 mg", "10 mg", "250 mg", "40 mg once daily", "12.5 mg twice daily", "100 mg", "2 mg", "20 mg twice daily", "75 mg"]


def _date(rng):
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2021, 2026)
    return rng.choice([f"{d:02}.{m:02}.{y}", f"{d:02}/{m:02}/{y}", f"{m:02}/{d:02}/{y}"])


def build(seed: int = 3, per_frame: int = 12) -> list[dict]:
    """[{frame, text, spans}] with each frame filled per_frame times with different words."""
    rng = random.Random(seed)
    rows, seen = [], set()
    for frame in FRAMES:
        for _ in range(per_frame):
            c, c2 = rng.sample(CONDITIONS, 2)
            d, d2 = rng.sample(DRUGS, 2)
            marked = frame.format(d=d, d2=d2, c=c, c2=c2, r=rng.choice(RELATIVES), rx=rng.choice(REACTIONS),
                                  lab=rng.choice(LABS), v=f"{rng.uniform(1, 200):.1f}", date=_date(rng), dose=rng.choice(DOSES))
            text, spans = entities.parse_markup(marked)
            if text not in seen:
                seen.add(text)
                rows.append({"frame": frame, "text": text, "spans": spans})
    return rows


def split_by_frame(rows: list[dict], fraction: float = 0.2, seed: int = 7) -> tuple[list[dict], list[dict]]:
    frames = sorted({r["frame"] for r in rows})
    random.Random(seed).shuffle(frames)
    held = set(frames[:max(1, round(len(frames) * fraction))])
    return [r for r in rows if r["frame"] not in held], [r for r in rows if r["frame"] in held]
