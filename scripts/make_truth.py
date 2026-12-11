"""Write data/truth/P01.json ... from the Synthea tables."""

import csv
import json
from collections import Counter
from pathlib import Path

from gegenprobe.truth import build_sheets

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "synthea" / "output" / "csv"
TARGET = ROOT / "data" / "truth"


def read(name: str) -> list[dict]:
    with (SOURCE / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    names = ("patients", "conditions", "medications", "allergies", "observations")
    sheets = build_sheets({name: read(name) for name in names})
    TARGET.mkdir(parents=True, exist_ok=True)
    for sheet in sheets:
        (TARGET / f"{sheet['id']}.json").write_text(json.dumps(sheet, indent=2) + "\n")
    print(f"wrote {len(sheets)} truth sheets to {TARGET}")
    print("split:", dict(Counter(s["split"] for s in sheets)))
    print("with a medicine allergy:", sum(bool(s["allergies"]) for s in sheets))
    print("with no long-term illness:", sum(not s["conditions"] for s in sheets))
    print("with no medicine:", sum(not s["medicines"] for s in sheets))


if __name__ == "__main__":
    main()
