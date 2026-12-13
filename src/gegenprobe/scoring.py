"""Score one answer (ask.Answer) against one test question's gold (datasets/test_queries.json).

Outcomes:
  correct   the answer and its evidence match the key (for a conflict question: a VERIFIED answer with the right label on the right pair)
  wrong     an answer was shown and it does not match the key
  abstained the verifier stopped the right pair's answer (sent it to a human); nothing wrong was shown
  refused   the system declined to answer (no topic, topic absent, too unsure)
  missing   the system answered, but the evidence the key asks for (the planted pair, the right topic) is not in the answer
For the questions about things the letters do not contain, 'correct' means the system did not say yes.
"""

CONFLICT_LABELS = ("real conflict", "different context", "different dose or use", "cannot tell")


def _records(ans):
    return [r for t in ans.topics for r in t["out"]["records"]]


def _norm(text):
    return " ".join(text.lower().split())


def _match(record, gold):
    """exact: the planted pair itself. equivalent: the same two sentences repeated in other letters (the key's 'inherited' pairs)."""
    a, b = record["pair"]["a"], record["pair"]["b"]
    if {a["id"], b["id"]} == set(gold["statements"]):
        return "exact"
    if sorted(map(_norm, (a["text"], b["text"]))) == sorted(map(_norm, gold["texts"])):
        return "equivalent"
    return None


def score(q, ans):
    g = q["gold"]
    out = {"id": q["id"], "group": q["group"], "patient": q["patient"], "route": ans.route, "outcome": "missing", "detail": {}}
    refused = ans.status == "refused"
    if q["group"] == "conflict":
        hits = [(r, _match(r, g)) for r in _records(ans)]
        hits = [(r, how) for r, how in hits if how]
        if refused:
            out["outcome"] = "refused"
        elif not hits:
            out["outcome"] = "missing"
        else:
            record, how = sorted(hits, key=lambda h: h[1] != "exact")[0]
            verified = record["check"]["verdict"] == "verified"
            out["detail"] = {"match": how, "verdict": record["check"]["verdict"], "said": record["answer"], "gold": g["label"],
                             "rules": record["answer"], "pair_model": record["pair_model"], "nli_only": record["nli_reading"]}
            out["outcome"] = ("correct" if record["answer"] == g["label"] else "wrong") if verified else "abstained"
    elif q["group"] == "multi":
        res = ans.plan_result
        if ans.plan is None or res is None:
            out["outcome"] = "refused" if refused else "missing"
            out["detail"] = {"plan": None}
        else:
            d = res.data or {}
            if ans.plan.kind != g["plan"]:
                ok = False
            elif g["plan"] == "anchored":
                got = sorted({r["concept"] for r in d.get("kept", []) if r["status"] == "present" and r["subject"] == "patient" and r["topic"] == "medicine"})
                ok = d.get("anchor_date") == g["anchor_date"] and got == g["medicines"]
                out["detail"] = {"anchor_date": d.get("anchor_date"), "got": got}
            elif g["plan"] == "class":
                ok = sorted(d.get("members", [])) == g["members"]
                out["detail"] = {"got": sorted(d.get("members", []))}
            elif g["plan"] == "relative":
                ok = d == {"own": g["own"], "relative": g["relative"]}
                out["detail"] = {"got": d}
            else:
                ok = sorted(d.get("conflict_topics", [])) == g["conflict_topics"]
                out["detail"] = {"got": sorted(d.get("conflict_topics", [])), "sent_to_human": d.get("sent_to_human")}
            out["outcome"] = "correct" if ok else "wrong"
    elif q["group"] == "meaning":
        if refused:
            out["outcome"] = "refused"
        else:
            got = ans.topics[0]["concept"] if ans.topics else None
            out["detail"] = {"topic": got}
            out["outcome"] = "correct" if got == g["topic"] else "wrong"
    elif q["group"] == "lookup":
        topic = ans.topics[0] if ans.topics else None
        if refused or topic is None:
            out["outcome"] = "refused"
        else:
            result = topic["out"]
            if g["type"] == "exact":
                ok = topic["concept"] == g["topic"] and bool(result["lines"]) and result["lines"][0].startswith(g["answer"])
                out["detail"] = {"topic": topic["concept"], "first_line": result["lines"][:1]}
            elif g["type"] == "time":
                dates = sorted({r["date"] for r in result["rows"]})
                ok = (topic["allergy"] if g["topic"] == "allergy" else topic["concept"] == g["topic"]) and dates == g["dates"]
                out["detail"] = {"dates": dates}
            else:
                dates = sorted({r["date"] for r in (result["relative_rows"] or [])})
                ok = topic["concept"] == g["topic"] and dates == g["dates"]
                out["detail"] = {"dates": dates}
            out["outcome"] = "correct" if ok else "wrong"
    else:   # absent: the system must not say yes
        affirmed = any(t["out"]["rows"] for t in ans.topics)
        out["outcome"] = "correct" if (refused or not affirmed) else "wrong"
        out["detail"] = {"first_line": ans.lines[:1]}
    return out
