# Data provenance

All patients are invented. No real person's data is used.

## Source
- Synthea (https://github.com/synthetichealth/synthea), Apache-2.0
- Build: `master-branch-latest` jar, downloaded 2026-12-11
- SHA-256: `1f3db1eba5fc4bb0808e1eab7a863801ddf77887ab71705f142ea9092390c15f`
- Java: Temurin 17.0.21.1

## Command (run inside `data/synthea/`)
```bash
java -jar synthea-with-dependencies.jar -s 42 -cs 42 -r 20261201 -p 40 -a 30-80 \
  --exporter.csv.export=true --exporter.fhir.export=false
```

## Result
49 patients: 40 alive, 9 deceased. Location: Massachusetts (Synthea default).

## Limits seen in the output (40 living patients)
- 9 have any allergy; 3 have a medicine allergy
- no family history entries
- most condition rows are findings or situations (employment, stress), not disorders
- all patients are US-based; names carry numeric suffixes

`data/` is not committed. Re-running the command with the same jar should recreate it.

## Truth sheets (`scripts/make_truth.py`, seed 42)
One JSON file per living patient in `data/truth/`. This is the answer key and is never indexed.

- Kept from Synthea: a fixed list of long-term illnesses, a fixed list of medicines shortened to
  name and dose, medicine allergies, the last two values of five measurements.
- Left out: social findings, sensitive entries, minor injuries and infections, combination
  products, contraceptives, anaesthetics.
- Added and marked `"from": "added"`: medicine allergies up to 12 patients, 1-2 family history
  entries, 2 denials and 1 suspicion per patient.
- Added allergies never name a medicine the patient was prescribed.
- Split by patient: 24 train, 8 tune, 8 test (7/2/3 of the allergy patients).
- First run: 5 patients have no long-term illness on the list, 4 have no listed medicine.

## Documents (`scripts/make_corpus.py`, seed 7)
- `data/corpus/Pxx/`: what the system reads. `data/key/Pxx.json`: what each sentence means; never indexed.
- 8 dated documents per patient (PDF, DOCX, TXT, HTML), plus an undated list for every second patient.
- Three styles (British, American, German clinic in English): drug and illness words, date order, lab units.
- First run: 336 documents, 2054 labelled statements, all found again by the loader.
- Planted pairs: 40 real conflict, 34 different context, 28 different dose or use, 16 cannot tell.
- Limits: sentences come from templates; hand-checked and hand-written test letters are still to do.
