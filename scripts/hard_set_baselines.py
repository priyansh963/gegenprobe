"""Score the cue-word rules on the hard set, overall and per category."""
from collections import defaultdict

from gegenprobe import claims, metrics

examples, reviewed = claims.load_hard_set()
print(f"{len(examples)} hard sentences, {reviewed} reviewed by him (labels are mine until he reviews)")
for task, rule in (("status", claims.rule_status), ("subject", claims.rule_subject), ("time", claims.rule_time)):
    for use_context in (False, True):
        hits = defaultdict(list)
        for e in examples:
            hits[e["category"]].append(rule(e, use_context) == e[task])
            hits["ALL"].append(rule(e, use_context) == e[task])
        line = "  ".join(f"{c} {sum(v) / len(v):.0%}" for c, v in sorted(hits.items(), key=lambda kv: kv[0] == "ALL"))
        print(f"{task:8}{'with context' if use_context else 'sentence only':14}{line}")
