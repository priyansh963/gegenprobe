"""Write data/tune_queries.json and data/tune_pool.json for the tune patients."""
import json
import sys
from collections import Counter

from gegenprobe.queries import build_pool, build_queries

split = sys.argv[1] if len(sys.argv) > 1 else "tune"
passages, statements = build_pool(split)
queries = build_queries(passages, statements)
json.dump(passages, open(f"data/{split}_pool.json", "w"), indent=1)
json.dump(queries, open(f"data/{split}_queries.json", "w"), indent=1)
print(len(passages), "passages,", len(queries), "queries")
print(Counter((q["kind"], q["style"]) for q in queries))
