"""Build one "truth sheet" per patient from Synthea tables.

The sheets are the answer key. They are never loaded into the search system.
Every fact says whether it came from Synthea or was added here.
"""

import random
import re

# Long-term illnesses worth writing about. Everything else is left out, including
# social findings and sensitive entries the project has no need for.
CONDITIONS = {
    "anemia", "ischemic heart disease", "essential hypertension",
    "chronic intractable migraine without aura", "metabolic syndrome x", "chronic sinusitis",
    "hyperlipidemia", "diabetes mellitus type 2", "hypertriglyceridemia",
    "chronic kidney disease stage 1", "chronic kidney disease stage 2", "hyperglycemia",
    "disorder of kidney due to diabetes mellitus",
    "microalbuminuria due to type 2 diabetes mellitus",
    "neuropathy due to type 2 diabetes mellitus", "osteoporosis", "osteoarthritis of knee",
    "myocardial infarction", "acute non-st segment elevation myocardial infarction",
    "acute st segment elevation myocardial infarction", "asthma", "rheumatoid arthritis",
    "sleep apnea", "atrial fibrillation", "fibromyalgia", "idiopathic atrophic hypothyroidism",
    "seizure disorder", "chronic obstructive bronchitis", "malignant neoplasm of colon",
    "primary malignant neoplasm of colon", "malignant neoplasm of breast", "polyp of colon",
}

MEDICINES = [
    "metformin", "lisinopril", "amlodipine", "hydrochlorothiazide", "simvastatin",
    "rosuvastatin", "lovastatin", "metoprolol", "atenolol", "valsartan", "ramipril",
    "verapamil", "warfarin", "clopidogrel", "prasugrel", "aspirin", "digoxin",
    "nitroglycerin", "alendronic acid", "levothyroxine", "albuterol", "fluticasone",
    "budesonide", "loratadine", "ibuprofen", "naproxen", "acetaminophen", "insulin",
    "ferrous sulfate", "amoxicillin", "penicillin v", "cephalexin", "ciprofloxacin",
    "doxycycline", "cefdinir",
]

LABS = {
    "Hemoglobin A1c/Hemoglobin.total in Blood": "HbA1c",
    "Systolic Blood Pressure": "systolic blood pressure",
    "Diastolic Blood Pressure": "diastolic blood pressure",
    "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay": "LDL cholesterol",
    "Body mass index (BMI) [Ratio]": "BMI",
}

# An added allergy must not clash with anything the patient was ever prescribed,
# or we would create a contradiction that the answer key does not know about.
ALLERGY_CLASHES = {
    "penicillin": ("penicillin", "amoxicillin"),
    "sulfonamide antibiotics": ("sulfamethoxazole",),
    "ibuprofen": ("ibuprofen", "naproxen", "aspirin"),
    "aspirin": ("aspirin", "ibuprofen", "naproxen"),
    "codeine": ("codeine",),
}
REACTIONS = ["rash", "hives", "facial swelling", "nausea"]

# Each entry lists words that, if found in the patient's illnesses, rule it out.
DENIABLE = {
    "chest pain": ("heart", "myocardial"),
    "shortness of breath": ("asthma", "bronchitis", "heart"),
    "headache": ("migraine",),
    "palpitations": ("atrial", "heart"),
    "dizziness": ("seizure",),
    "nausea": ("neoplasm",),
    "night sweats": ("neoplasm",),
    "ankle swelling": ("kidney", "heart"),
    "stroke": (),
    "tuberculosis": (),
}
SUSPECTABLE = {
    "gout": (),
    "acid reflux": (),
    "carpal tunnel syndrome": (),
    "early cataract": (),
    "hypothyroidism": ("hypothyroidism",),
    "sleep apnea": ("sleep apnea",),
    "anemia": ("anemia",),
}

FAMILY_CONDITIONS = [
    "type 2 diabetes", "high blood pressure", "heart attack", "breast cancer",
    "colon cancer", "stroke", "asthma",
]
RELATIVES = ["mother", "father", "sister", "brother"]

ALLERGY_PATIENTS = 12
# (patients with a medicine allergy, patients without) in each group
SPLIT = {"train": (7, 17), "tune": (2, 6), "test": (3, 5)}


def shorten_medicine(description: str) -> tuple[str, str] | None:
    """Return (name, dose) the way a doctor would write it, or None to leave it out."""
    text = " ".join(description.lower().split())
    if text.startswith("insulin"):
        return "insulin", ""
    if " / " in text:  # combination products are left out
        return None
    name = next((m for m in MEDICINES if re.search(rf"\b{m}\b", text)), None)
    if name is None:
        return None
    dose = re.search(r"([\d.]+) mg(?!/)", text)
    if not dose:
        return name, ""
    value = float(dose.group(1))
    return (name, f"{value * 1000:g} mcg") if value < 0.1 else (name, f"{value:g} mg")


def build_sheets(tables: dict[str, list[dict]], seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    living = sorted((p for p in tables["patients"] if not p["DEATHDATE"]), key=lambda p: p["Id"])
    rows = {name: _by_patient(tables[name]) for name in
            ("conditions", "medications", "allergies", "observations")}

    sheets, prescribed = [], []
    for number, person in enumerate(living, 1):
        key = person["Id"]
        medicines_text = " ".join(m["DESCRIPTION"].lower() for m in rows["medications"].get(key, []))
        prescribed.append(medicines_text)
        sheets.append({
            "id": f"P{number:02}",
            "name": " ".join(re.sub(r"\d+", "", person[k]) for k in ("FIRST", "LAST")),
            "born": person["BIRTHDATE"],
            "sex": person["GENDER"],
            "conditions": _conditions(rows["conditions"].get(key, [])),
            "medicines": _medicines(rows["medications"].get(key, [])),
            "allergies": _drug_allergies(rows["allergies"].get(key, [])),
            "labs": _labs(rows["observations"].get(key, [])),
        })

    _add_allergies(sheets, prescribed, rng)
    for sheet in sheets:
        _add_statements(sheet, rng)
    _assign_split(sheets, rng)
    return sheets


def _by_patient(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["PATIENT"], []).append(row)
    return grouped


def _periods(entries: list[tuple]) -> dict[tuple, list[str]]:
    """Merge repeated rows into one (start, stop) per key. An empty stop means ongoing."""
    merged: dict[tuple, list[str]] = {}
    for key, start, stop in entries:
        if key not in merged:
            merged[key] = [start, stop]
        else:
            first, last = merged[key]
            merged[key] = [min(first, start), "" if not last or not stop else max(last, stop)]
    return merged


def _conditions(rows: list[dict]) -> list[dict]:
    entries = []
    for row in rows:
        name = re.sub(r"\s*\([^()]*\)$", "", row["DESCRIPTION"]).lower()
        if name in CONDITIONS:
            entries.append(((name,), row["START"][:10], row["STOP"][:10]))
    return [{"name": name, "start": start, "stop": stop, "from": "synthea"}
            for (name,), (start, stop) in sorted(_periods(entries).items())]


def _medicines(rows: list[dict]) -> list[dict]:
    entries = []
    for row in rows:
        short = shorten_medicine(row["DESCRIPTION"])
        if short:
            entries.append((short, row["START"][:10], row["STOP"][:10]))
    found = [{"name": name, "dose": dose, "start": start, "stop": stop, "from": "synthea"}
             for (name, dose), (start, stop) in sorted(_periods(entries).items())]
    # Only the newest dose of a medicine can still be ongoing.
    for medicine in found:
        newer = [m["start"] for m in found
                 if m["name"] == medicine["name"] and m["start"] > medicine["start"]]
        if newer and not medicine["stop"]:
            medicine["stop"] = min(newer)
    return found


def _drug_allergies(rows: list[dict]) -> list[dict]:
    return [{"substance": "penicillin" if row["DESCRIPTION"].startswith("Penicillin")
             else row["DESCRIPTION"].lower(),
             "reaction": re.sub(r"\s*\([^()]*\)$", "", row.get("DESCRIPTION1", "")).lower(),
             "since": row["START"][:10], "from": "synthea"}
            for row in rows if row["CATEGORY"] == "medication"]


def _labs(rows: list[dict]) -> list[dict]:
    values: dict[str, list[dict]] = {}
    for row in sorted(rows, key=lambda r: r["DATE"]):
        name = LABS.get(row["DESCRIPTION"])
        if name:
            values.setdefault(name, []).append(
                {"name": name, "value": row["VALUE"], "unit": row["UNITS"],
                 "date": row["DATE"][:10], "from": "synthea"})
    return [entry for name in sorted(values) for entry in values[name][-2:]]


def _add_allergies(sheets: list[dict], prescribed: list[str], rng: random.Random) -> None:
    have = sum(bool(s["allergies"]) for s in sheets)
    order = list(range(len(sheets)))
    rng.shuffle(order)
    for i in order:
        if have >= ALLERGY_PATIENTS:
            return
        if sheets[i]["allergies"]:
            continue
        safe = [drug for drug, clashes in ALLERGY_CLASHES.items()
                if not any(word in prescribed[i] for word in clashes)]
        if safe:
            year = rng.randint(int(sheets[i]["born"][:4]) + 10, 2020)
            sheets[i]["allergies"].append(
                {"substance": rng.choice(safe), "reaction": rng.choice(REACTIONS),
                 "since": f"{year}-01-01", "from": "added"})
            have += 1


def _add_statements(sheet: dict, rng: random.Random) -> None:
    illnesses = " ".join(c["name"] for c in sheet["conditions"])

    def allowed(options: dict) -> list[str]:
        return [name for name, blockers in options.items()
                if not any(word in illnesses for word in blockers)]

    family = []
    for relative, condition in zip(rng.sample(RELATIVES, rng.choice((1, 2))),
                                   rng.sample(FAMILY_CONDITIONS, 2)):
        if condition == "breast cancer" and relative in ("father", "brother"):
            relative = "mother"
        family.append({"relative": relative, "condition": condition, "from": "added"})
    sheet["family_history"] = family
    sheet["denied"] = [{"name": n, "from": "added"} for n in rng.sample(allowed(DENIABLE), 2)]
    sheet["suspected"] = [{"name": rng.choice(allowed(SUSPECTABLE)), "from": "added"}]


def _assign_split(sheets: list[dict], rng: random.Random) -> None:
    allergic = [s for s in sheets if s["allergies"]]
    others = [s for s in sheets if not s["allergies"]]
    rng.shuffle(allergic)
    rng.shuffle(others)
    for group, (with_allergy, without) in SPLIT.items():
        for sheet in [allergic.pop() for _ in range(min(with_allergy, len(allergic)))]:
            sheet["split"] = group
        for sheet in [others.pop() for _ in range(min(without, len(others)))]:
            sheet["split"] = group
