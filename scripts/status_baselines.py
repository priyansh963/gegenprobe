"""Score the cue-word rules on the claims of one split. Usage: python scripts/status_baselines.py [split]"""
import json
import sys
from collections import Counter

from gegenprobe import claims, metrics

split = sys.argv[1] if len(sys.argv) > 1 else "tune"
examples = [json.loads(line) for line in open(f"data/claims_{split}.jsonl")]
print(f"{split}: {len(examples)} sentences")
for task, labels, rule in (("status", claims.STATUSES, claims.rule_status), ("subject", claims.SUBJECTS, claims.rule_subject)):
    for use_context in (False, True):
        true = [e[task] for e in examples]
        predicted = [rule(e, use_context) for e in examples]
        report = metrics.classification_report(true, predicted, labels)
        detail = "  ".join(f"{label} F1 {report[label]['f1']:.2f}" for label in labels)
        print(f"{task:8}{'with context' if use_context else 'sentence only':14} accuracy {report['accuracy']:.3f}  "
              f"macro-F1 {report['macro_f1']:.3f}  {detail}")
        wrong = Counter((e["text"][:40], e["lead"] or e["heading"], t, p)
                        for e, t, p in zip(examples, true, predicted) if t != p)
        if use_context:
            for (text, context, t, p), n in wrong.most_common(4):
                print(f"     wrong x{n}: {text!r} under {context!r}: true {t}, predicted {p}")
