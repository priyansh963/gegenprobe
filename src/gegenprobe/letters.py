"""Write each patient's documents from the truth sheet and plant known differences.

Alongside the files we keep a key: what every sentence means, and which pairs of
sentences were planted to differ. The key is for training and scoring only.
"""

import html
import random
from datetime import date
from pathlib import Path

import docx
from fpdf import FPDF

# (file type, kind of document, sections it contains)
PLAN = [
    ("pdf", "discharge", ["conditions", "medicines", "allergies", "family"]),
    ("docx", "clinic_note", ["review", "conditions", "allergies"]),
    ("txt", "clinic_note", ["review", "medicines", "family"]),
    ("html", "lab_report", ["labs"]),
    ("txt", "medicine_list", ["medicines", "allergies"]),
    ("docx", "clinic_note", ["review", "medicines", "conditions"]),
    ("pdf", "referral", ["conditions", "medicines", "review"]),
    ("txt", "follow_up", ["review", "conditions", "allergies"]),
]
TITLES = {
    "discharge": "Hospital discharge letter", "clinic_note": "Clinic note",
    "lab_report": "Laboratory report", "medicine_list": "Medicine list",
    "referral": "Referral letter", "follow_up": "Follow-up note",
}
HEADINGS = {
    "conditions": ["Diagnoses", "Medical history", "Problems"],
    "medicines": ["Medication", "Current medicines", "Drugs on admission"],
    "allergies": ["Allergies", "Drug allergies"],
    "family": ["Family history"],
    "review": ["History", "Today", "Assessment"],
}
DATE_FORMAT = {"uk": "%d/%m/%Y", "us": "%m/%d/%Y", "de": "%d.%m.%Y"}

# Words for the same thing. The first British, American and German choices differ on purpose.
CONDITION_WORDS = {
    "essential hypertension": ["hypertension", "high blood pressure", "essential hypertension"],
    "diabetes mellitus type 2": ["type 2 diabetes", "T2DM", "diabetes mellitus type 2"],
    "hyperlipidemia": ["hyperlipidaemia", "high cholesterol", "hyperlipidemia"],
    "ischemic heart disease": ["ischaemic heart disease", "coronary heart disease", "ischemic heart disease"],
    "anemia": ["anaemia", "anemia", "low haemoglobin"],
    "myocardial infarction": ["myocardial infarction", "heart attack", "MI"],
}
DRUG_WORDS = {"acetaminophen": {"uk": "paracetamol", "de": "paracetamol"},
              "albuterol": {"uk": "salbutamol", "de": "salbutamol"}}

SYMPTOMS = {"chest pain", "shortness of breath", "headache", "palpitations", "dizziness",
            "nausea", "night sweats", "ankle swelling"}
# Family conditions and the words that show the patient has the same thing.
SAME_AS_PATIENT = {
    "type 2 diabetes": "diabetes", "high blood pressure": "hypertension",
    "heart attack": "myocardial", "breast cancer": "neoplasm of breast",
    "colon cancer": "neoplasm of colon", "stroke": "stroke", "asthma": "asthma",
}


class _Writer:
    """Collects statements and gives each one an id."""

    def __init__(self, patient: str):
        self.patient, self.count = patient, 0

    def statement(self, text, kind, concept, status="present", subject="patient", value="", section=""):
        self.count += 1
        return {"id": f"{self.patient}-s{self.count:03}", "text": text, "kind": kind,
                "concept": concept, "status": status, "subject": subject, "value": value,
                "section": section}


def _active(entry: dict, day: str) -> bool:
    return entry["start"] <= day and (not entry["stop"] or entry["stop"] > day)


def _condition_word(name: str, style: str, rng: random.Random) -> str:
    words = CONDITION_WORDS.get(name)
    if not words:
        return name
    return words[{"uk": 0, "us": 1, "de": 2}[style]] if rng.random() < 0.7 else rng.choice(words)


def _drug(name: str, style: str) -> str:
    return DRUG_WORDS.get(name, {}).get(style, name)


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:] + "."


def _milligrams(dose: str) -> tuple[float, str] | None:
    number, _, unit = dose.partition(" ")
    return (float(number), unit) if number else None


def build_documents(sheet: dict, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Return (documents, plants) for one patient."""
    patient = sheet["id"]
    rng = random.Random(f"{seed}-{patient}")
    writer = _Writer(patient)
    # Eight visit dates in order. The lab report comes last, after the newest result.
    days = sorted(date.fromordinal(rng.randint(date(2022, 1, 1).toordinal(), date(2026, 11, 25).toordinal()))
                  for _ in PLAN)
    documents = []
    for number, ((suffix, kind, wanted), day) in enumerate(zip(PLAN, days), 1):
        if kind == "lab_report":
            newest = max((lab["date"] for lab in sheet["labs"]), default=day.isoformat())
            day = max(day, date.fromisoformat(newest))
        style = rng.choice(["uk", "us", "de"])
        document = {"file": f"{patient}_{number:02}_{kind}.{suffix}", "type": kind, "style": style,
                    "date": day.isoformat(), "origin": "official" if kind in ("discharge", "lab_report") else "member",
                    "sections": [], "statements": []}
        for section in wanted:
            _fill(document, section, sheet, writer, rng, nested=suffix == "txt" and rng.random() < 0.35)
        documents.append(document)

    plants = []
    _plant_conflict(documents, sheet, writer, rng, plants)
    _plant_context(documents, sheet, writer, rng, plants)
    _plant_dose_and_unclear(documents, sheet, writer, rng, plants)
    return documents, plants


def _add(document: dict, heading: str, statements: list[dict], lead: list[str] | None = None) -> None:
    if not statements:
        return
    for statement in statements:
        statement["section"] = " > ".join([*(lead or []), heading])
    document["sections"].append({"lead": lead or [], "heading": heading,
                                 "lines": [s["id"] for s in statements]})
    document["statements"].extend(statements)


def _fill(document, section, sheet, writer, rng, nested):
    style, day = document["style"], document["date"]
    if section == "labs":
        _add_labs(document, sheet, writer)
        return
    heading = rng.choice(HEADINGS[section])
    if section == "conditions":
        _add(document, heading, [
            writer.statement(_sentence(_condition_word(c["name"], style, rng)), "condition", c["name"])
            for c in sheet["conditions"] if _active(c, day)])
    elif section == "medicines":
        _add(document, heading, [
            writer.statement(_sentence(f"{_drug(m['name'], style)} {m['dose']}".strip()), "medicine",
                             m["name"], value=m["dose"])
            for m in sheet["medicines"] if _active(m, day)])
    elif section == "allergies":
        found = [writer.statement(
            _sentence(f"{a['substance']}" + (f" ({a['reaction']})" if a["reaction"] else "")),
            "allergy", a["substance"]) for a in sheet["allergies"] if a["since"] <= day]
        if not found and not sheet["allergies"]:
            found = [writer.statement(rng.choice(["No known drug allergies.", "NKDA.", "No drug allergies."]),
                                      "allergy", "drug allergy", status="denied")]
        _add(document, heading, found)
    elif section == "family":
        for f in sheet["family_history"]:
            if nested:
                _add(document, f["relative"].title(), [writer.statement(
                    _sentence(f["condition"]), "family", f["condition"], "family", f["relative"])],
                    lead=["Family history"])
        if not nested:
            _add(document, heading, [writer.statement(
                f"{f['relative'].title()} had {f['condition']}.", "family", f["condition"],
                "family", f["relative"]) for f in sheet["family_history"]])
    else:
        denied = rng.choice(sheet["denied"])["name"]
        suspected = rng.choice(sheet["suspected"])["name"]
        if nested:
            _add(document, "On review", [writer.statement(
                _sentence(denied), "symptom", denied, status="denied")], lead=["Ruled out"])
            first = []
        else:
            words = (f"Denies {denied}." if denied in SYMPTOMS else f"No history of {denied}.")
            first = [writer.statement(words, "symptom", denied, status="denied")]
        maybe = writer.statement(rng.choice([f"Possible {suspected}.", f"Query {suspected}.",
                                             f"Suspected {suspected}."]),
                                 "condition", suspected, status="suspected")
        _add(document, heading, [*first, maybe])


def _add_labs(document, sheet, writer):
    style = document["style"]
    dates = sorted({lab["date"] for lab in sheet["labs"]})
    if not dates:
        return
    columns = [date.fromisoformat(d).strftime(DATE_FORMAT[style]) for d in dates]
    rows, statements = [], []
    for name in sorted({lab["name"] for lab in sheet["labs"]}):
        values, unit = {}, ""
        for lab in (x for x in sheet["labs"] if x["name"] == name):
            number, unit = float(lab["value"]), lab["unit"].replace("mm[Hg]", "mmHg")
            if style == "uk" and name == "LDL cholesterol":
                number, unit = number / 38.67, "mmol/L"
            if style == "uk" and name == "HbA1c":
                number, unit = round((number - 2.15) * 10.929), "mmol/mol"
            values[lab["date"]] = f"{number:.1f}" if name != "HbA1c" or style != "uk" else str(number)
        label = f"{name} ({unit})"
        row = [label, *[values.get(d, "") for d in dates]]
        rows.append(row)
        # The same text the loader produces for a table row.
        named = zip(["Test", *columns], row)
        text = (" | ".join(f"{k}: {v}" for k, v in named if v) if len(columns) >= 2
                else " | ".join(row))
        statements.append(writer.statement(text, "lab", name, value=" ; ".join(filter(None, row[1:]))))
    document["table"] = [["Test", *columns], *rows]
    document["statements"].extend(statements)


def _remove(document, concept):
    gone = {s["id"] for s in document["statements"] if s["concept"] == concept and s["status"] == "present"}
    document["statements"] = [s for s in document["statements"] if s["id"] not in gone]
    for section in document["sections"]:
        section["lines"] = [i for i in section["lines"] if i not in gone]
    document["sections"] = [s for s in document["sections"] if s["lines"]]


def _find(documents, **match):
    return [(d, s) for d in documents for s in d["statements"]
            if all(s[k] == v for k, v in match.items())]


def _plant_conflict(documents, sheet, writer, rng, plants):
    """One pair that really cannot both be true."""
    notes = [d for d in documents if d["type"] not in ("lab_report", "discharge")]
    if sheet["allergies"]:
        substance = sheet["allergies"][0]["substance"]
        stated = _find(documents, kind="allergy", concept=substance, status="present")
        if stated:
            first_doc, first = stated[0]
            target = rng.choice([d for d in notes if d is not first_doc])
            for allergy in sheet["allergies"]:
                _remove(target, allergy["substance"])
            second = writer.statement("No known drug allergies.", "allergy", "drug allergy", status="denied")
            _add(target, "Allergy status", [second])
            plants.append({"type": "real conflict", "statements": [first["id"], second["id"]]})
            return
    stated = _find(documents, kind="condition", status="present")
    if stated:
        first_doc, first = rng.choice(stated)
        started = next(c["start"] for c in sheet["conditions"] if c["name"] == first["concept"])
        later = [d for d in notes if d is not first_doc and d["date"] > started]
        if later:
            target = rng.choice(later)
            _remove(target, first["concept"])
            second = writer.statement(f"No history of {_condition_word(first['concept'], target['style'], rng)}.",
                                      "condition", first["concept"], status="denied")
            _add(target, "Of note", [second])
            plants.append({"type": "real conflict", "statements": [first["id"], second["id"]]})
            return
    # No illness to contradict: contradict the family history instead.
    entry = sheet["family_history"][0]
    stated = _find(documents, kind="family", concept=entry["condition"], status="family")
    first_doc, first = stated[0]
    target = rng.choice([d for d in notes if d is not first_doc])
    second = writer.statement(f"{entry['relative'].title()} never had {entry['condition']}.", "family",
                              entry["condition"], "denied", entry["relative"])
    _add(target, "Relatives", [second])
    plants.append({"type": "real conflict", "statements": [first["id"], second["id"]]})


def _plant_context(documents, sheet, writer, rng, plants):
    """A relative has it, the patient does not: both true."""
    illnesses = " ".join(c["name"] for c in sheet["conditions"])
    for entry in sheet["family_history"]:
        condition = entry["condition"]
        stated = _find(documents, kind="family", concept=condition, status="family")
        if SAME_AS_PATIENT[condition] in illnesses or not stated:
            continue
        first_doc, first = stated[0]
        target = rng.choice([d for d in documents if d is not first_doc and d["type"] != "lab_report"])
        second = writer.statement(f"No history of {condition}.", "condition", condition, status="denied")
        _add(target, "Personal history", [second])
        plants.append({"type": "different context", "statements": [first["id"], second["id"]]})
        return


def _plant_dose_and_unclear(documents, sheet, writer, rng, plants):
    stated = [(d, s) for d, s in _find(documents, kind="medicine") if _milligrams(s["value"])]
    for first_doc, first in stated:
        amount, unit = _milligrams(first["value"])
        again = [(d, s) for d, s in stated if s["concept"] == first["concept"]
                 and s["value"] == first["value"] and d is not first_doc]
        if again:
            # Half the dose twice a day: written differently, same daily amount.
            second_doc, second = again[-1]
            half = f"{amount / 2:g} {unit}"
            second["text"] = _sentence(f"{_drug(second['concept'], second_doc['style'])} {half} twice daily")
            second["value"] = f"{half} twice daily"
            plants.append({"type": "different dose or use", "statements": [first["id"], second["id"]]})
            break
    # Every second patient gets an undated list with another dose and no explanation.
    if int(sheet["id"][1:]) % 2 == 0 and stated:
        first_doc, first = stated[0]
        amount, unit = _milligrams(first["value"].replace(" twice daily", ""))
        second = writer.statement(_sentence(f"{first['concept']} {amount * 3:g} {unit}"), "medicine",
                                  first["concept"], value=f"{amount * 3:g} {unit}")
        loose = {"file": f"{sheet['id']}_09_undated_list.txt", "type": "medicine_list", "style": "us",
                 "date": "", "origin": "member", "sections": [], "statements": []}
        _add(loose, "Medication", [second])
        documents.append(loose)
        plants.append({"type": "cannot tell", "statements": [first["id"], second["id"]]})


def _lines(document: dict, sheet: dict) -> list[tuple[str, str]]:
    """The document as (kind, text) lines: title, plain, heading or text."""
    style = document["style"]
    lines = [("title", TITLES[document["type"]]),
             ("plain", f"Patient: {sheet['name']} ({sheet['id']})"),
             ("plain", "Date of birth: " + date.fromisoformat(sheet["born"]).strftime(DATE_FORMAT[style]))]
    if document["date"]:
        lines.append(("plain", "Date: " + date.fromisoformat(document["date"]).strftime(DATE_FORMAT[style])))
    by_id = {s["id"]: s for s in document["statements"]}
    for section in document["sections"]:
        lines += [("heading", name) for name in [*section["lead"], section["heading"]]]
        lines += [("text", by_id[i]["text"]) for i in section["lines"]]
    return lines


def _save(document: dict, sheet: dict, path: Path) -> None:
    lines = _lines(document, sheet)
    if path.suffix == ".txt":
        out, previous = [], ""
        for kind, text in lines:
            if kind == "heading" and previous != "heading":
                out.append("")
            out.append(text + ":" if kind == "heading" else text)
            previous = kind
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    elif path.suffix == ".docx":
        word = docx.Document()
        for kind, text in lines:
            if kind == "title":
                word.add_paragraph(text)
            else:
                word.add_paragraph(text + ":" if kind == "heading" else text)
        word.save(str(path))
    elif path.suffix == ".pdf":
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        for kind, text in lines:
            pdf.multi_cell(0, 6, text + ":" if kind == "heading" else text,
                           new_x="LMARGIN", new_y="NEXT")
        pdf.output(str(path))
    else:
        head = "".join(f"<p>{html.escape(t)}</p>" for _, t in lines)
        table = ""
        if "table" in document:
            first, *rest = document["table"]
            table = "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in first) + "</tr>"
            table += "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
                             for row in rest) + "</table>"
        path.write_text(f"<!doctype html><meta charset='utf-8'><body>{head}{table}</body>\n", encoding="utf-8")


def write_corpus(sheet: dict, folder: Path, seed: int = 7) -> tuple[list[dict], list[dict]]:
    documents, plants = build_documents(sheet, seed)
    folder.mkdir(parents=True, exist_ok=True)
    for document in documents:
        _save(document, sheet, folder / document["file"])
    return documents, plants
