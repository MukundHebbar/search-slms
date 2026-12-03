import json, sys
from collections import Counter
G = json.load(open(sys.argv[1]))
for end in ("audited_answer", "budget_exhausted"):
    v = [e for e in G if e["end"] == end]
    print(end, f"{sum(e['correct'] for e in v)}/{len(v)} correct | gold curated {sum(bool(e.get('gold_curated')) for e in v)}")
print("actions:", dict(Counter(a for e in G for a in e.get("actions", []))))
print("auditor rejections:", sum(1 for e in G for a in e.get("audits", []) if str(a.get("verdict", "")).startswith("search_more")))
