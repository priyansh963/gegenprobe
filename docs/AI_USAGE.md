# AI usage declaration (running log)

Required by the examination brief. Updated as the work happens, not afterwards.
Assistant: Claude (Anthropic).

| Date | Request (summary) | AI produced | Decision taken by Priyansh | How it was verified | Corrections |
|---|---|---|---|---|---|
| 2026-12-10 | Design options for finance and patient records; supply chain discussion | Two design documents, comparison | Build shared parts first; finance if no professor approval for healthcare by 17:00 | To be reviewed by Priyansh | none yet |
| 2026-12-10 | Set up repository | Project skeleton, .gitignore, build plan | Name `gegenprobe`, private repository | Package test: see first test run | none yet |
| 2026-12-10 | Build Task 1: document loading | `loading.py`, `test_loading.py` | Approved the build plan and start of Task 1 | 14 tests passed in the assistant's Linux shell; Mac run pending | `egg-info` was committed by mistake; added to `.gitignore` |
| 2026-12-10 | Build Task 2: store and incremental addition | `store.py`, `test_store.py` | Continued with the approved plan; Task 1 run on the Mac (14 passed) | New tests run in the assistant's Linux shell; Mac run pending | none yet |
| 2026-12-10 | Record professor's approval and update the design | Design and plan updated | Patient records domain; biometric and video checks as stretch goals; each task is explained and discussed before code is written | Priyansh to review the design | none |
| 2026-12-10 | Keep the heading above each passage | Heading detection in `loading.py`, `heading` column in `store.py`, `test_headings.py` | Priyansh chose a separate heading field over gluing it into the text, so quotes stay exact | Tests run in the assistant's Linux shell; Mac run pending | Gap found in review: "Diabetes" under "Family history" lost its heading |
| 2026-12-10 | Nested headings: loader rule or model context? | Options and comparison | Priyansh proposed using BERT's context and chose it over the assistant's loader rule | Loader output checked by running the example; classifier not built | Assistant wrongly said "Ruled out" was discarded; it is kept as the previous passage |
| 2026-12-10 | Keep column headings with table values | Table labelling in `loading.py`, `test_tables.py` | Priyansh chose to fix it rather than record a limitation | Tests run in the assistant's Linux shell; Mac run pending | none yet |
| 2026-12-11 | Generate synthetic patients | Synthea command, `docs/DATA.md`, summary of the output | Priyansh chose Synthea and ran it | Output counted from the CSV files | none |
| 2026-12-11 | Build truth sheets | `truth.py`, `make_truth.py`, `test_truth.py`, lists of kept conditions and medicines | Priyansh approved the keep/add split and the amounts | Tests and one run in the assistant's Linux shell; sheets to be spot-checked by Priyansh | none yet |
| 2026-12-11 | Generate patient documents with planted differences | `letters.py`, `make_corpus.py`, `test_letters.py`, wording lists | Priyansh chose generated letters plus checked and hand-written test letters | Tests; every key statement found by the loader; script check for unplanted denials (none found) | Found by reading output: the loader read HTML comments and doctype as text; fixed with a test |
