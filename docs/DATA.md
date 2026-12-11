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
