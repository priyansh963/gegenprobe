# Constraints: gegenprobe

What limits this project, what it must never do, and how we judge it. Written 12 Dec 2026.

## 1. Who uses it and what hurts

A reviewer faces many patient-record documents from different sources. Two documents can disagree (an allergy, a dose, a diagnosis) and nobody notices. The system finds such disagreements, says whether they are real conflicts or only differences (period, context, dose or use), and shows the evidence.

Out of scope: medical analysis. The professor (Swati, 10 Dec) asked for the focus to be on NLP techniques for identifying and evaluating contradictions, and approved synthetic data.

## 2. Hard limits

- Solo project. Presentation Tuesday 15 December 2026. About three working days remain, so depth beats breadth.
- Data is synthetic (336 documents, 2054 statements, 40 patients). Ground truth comes from a generator key, so we know every planted case.
- Split by patient: 24 train, 8 tune, 8 test (seed 42). The test split is used only for final numbers.
- Runs on one laptop. Models are small (MedEmbed-small, 33M parameters). No paid APIs.
- Only licences we can state are used (Apache-2.0, MIT, public domain). Where a model states none, that is written down.

## 3. What must never happen

- Silently trusting a document from a non-authority source. Every document is stored as official or member-supplied, and trust labels depend on it.
- Stating a conflict without pointing to the exact two passages that clash.
- Claiming certainty the system does not have. Low-confidence cases get the label "cannot tell" and go to the human reviewer.
- Tuning on the test split.

## 4. How we judge it

Planted case types (known counts): real conflict 40, different context 34, different dose or use 28, cannot tell 16.

- Retrieval: recall@10, MRR, nDCG@10 with 95% bootstrap ranges. BM25 vs. dense models vs. fusion vs. a router, on 183 tune queries. The final set of 50+ independently verified queries is separate from these.
- Status of a claim (present, denied, suspected) and subject (patient or relative): cue-word rules vs. a ready-made clinical model vs. a model fine-tuned on the train patients. Reported on two sets: the generated set (easy, rules score about 99%) and a hand-written hard set of 114 sentences (rules score 46%).
- Difference reasons: rules vs. ready-made NLI vs. a fine-tuned model, with precision and recall per type.
- Verifier and abstention are evaluated on their own.
- Ablations (heading context, model size, exact vs. approximate search, latency) and a written list of failures we found and did not fix.

## 5. Split of work

The system retrieves, extracts claims, compares, labels and explains. A human confirms authority and resolves flagged conflicts.

## 6. Deliberately not built

Fingerprint or video verification, any real patient data, and medical advice. If shown at all, they are design slides marked as future work.

## 7. Known weaknesses (so far)

- The generator uses only about six cue phrases, so generated-set scores overstate real-world accuracy. The hard set exists to show this.
- The hard-set labels were drafted by the assistant and are not final until reviewed by the author.
- Paraphrase queries are hand-written in a lookup table that is also awaiting review.
- Synthetic notes are cleaner than real ones, so results will not transfer unchanged.
