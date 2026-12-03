"""CPU-side audit of the 9B traces (output of extract.py).

usage: python analyze.py TRACES_JSONL CORPUS_JSONL RUNS_CSV_GLOB...
RUNS_CSV_GLOB: name=path pairs of detailed_judge_results.csv for cross-run agreement.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict

traces_path, corpus_path = sys.argv[1:3]
other_runs = dict(a.split("=", 1) for a in sys.argv[3:])
T = [json.loads(l) for l in open(traces_path)]
n = len(T)


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


STOP = set("the a an of in on at to for and or is was were be by with from that this which who what when where it its as their his her they he she has have had did does do not but".split())


def content(s):
    return {w for w in words(s) if w not in STOP and len(w) > 2}


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


print("=" * 80, "\nQ2. When an evidence/gold doc shows up in the top-5, does the model notice it?")
seen = Counter()
opened = Counter()
mentioned = Counter()
for t in T:
    opened_ids = {s["docid"] for s in t["steps"] if s["tool"] != "search"}
    for k, s in enumerate(t["steps"]):
        if s["tool"] != "search":
            continue
        nxt = " ".join(x["reasoning"] for x in t["steps"][k + 1:k + 2]) + (t["final_reasoning"] if k == len(t["steps"]) - 1 else "")
        nxt_l = nxt.lower()
        for h in s["hits"]:
            lab = h["label"]
            seen[lab] += 1
            if h["docid"] in opened_ids:
                opened[lab] += 1
            m = re.search(r"title:\s*(.+)", h["snippet"])
            title = m.group(1).strip().lower() if m else ""
            tw = [w for w in content(title)][:6]
            if h["docid"] in nxt or (len(tw) >= 2 and sum(w in nxt_l for w in tw) >= max(2, int(0.6 * len(tw)))):
                mentioned[lab] += 1
for lab, name in (("G", "gold"), ("E", "evidence (non-gold)"), ("-", "other/negative")):
    print(f"  {name:22s} shown {seen[lab]:5d}x | opened later {pct(opened[lab], seen[lab]):>4} | discussed in the very next thought {pct(mentioned[lab], seen[lab]):>4}")
first_gold_rank = []
for t in T:
    for s in t["steps"]:
        if s["tool"] == "search":
            r = [i for i, h in enumerate(s["hits"], 1) if h["label"] == "G"]
            if r:
                first_gold_rank.append(r[0])
print("  rank of gold doc when shown:", dict(sorted(Counter(first_gold_rank).items())))
gets = [s for t in T for s in t["steps"] if s["tool"] != "search"]
print(f"  get_document calls: {len(gets)} total over {n} questions; label of opened docs: {dict(Counter(s['label'] for s in gets))}")

print("=" * 80, "\nQ2b/Q7. Is the answer even visible in the 512-token preview of a gold doc?")
need = {d for t in T for d in t["gold"]}
corpus = {}
for line in open(corpus_path):
    d = json.loads(line)
    if d["_id"] in need:
        corpus[d["_id"]] = d["text"]
in_preview = anywhere = total = 0
offsets = []
for t in T:
    ans = t["answer"].strip().lower()
    if len(ans) < 3:
        continue
    for d in t["gold"]:
        txt = corpus.get(d, "").lower()
        if not txt:
            continue
        total += 1
        pos = txt.find(ans)
        if pos >= 0:
            anywhere += 1
            offsets.append(pos // 4)  # ~4 chars per token
            if pos < 512 * 4:
                in_preview += 1
offsets.sort()
print(f"  gold docs checked {total}: answer string appears anywhere {pct(anywhere, total)}, within first ~512 tokens {pct(in_preview, total)}")
if offsets:
    print(f"  token offset of first answer mention: median ~{offsets[len(offsets) // 2]}, p75 ~{offsets[3 * len(offsets) // 4]}, p90 ~{offsets[9 * len(offsets) // 10]}")
qc = []
for t in T:
    cq = content(t["question"])
    for d in t["evidence"]:
        txt = corpus.get(d)
        if txt and cq:
            head = content(txt[:2048])
            full = content(txt)
            qc.append((len(cq & head) / len(cq), len(cq & full) / len(cq)))
if qc:
    print(f"  (gold docs) share of question's content words present: preview {100 * sum(a for a, _ in qc) / len(qc):.0f}% vs whole doc {100 * sum(b for _, b in qc) / len(qc):.0f}%")

print("=" * 80, "\nQ1. What do its queries look like?")
rows = []
for t in T:
    qw = content(t["question"])
    qs = [s["args"].get("query", "") for s in t["steps"] if s["tool"] == "search"]
    for k, q in enumerate(qs):
        w = content(q)
        novel = [x for x in re.findall(r"\b[A-Z][a-zA-Z]+\b", q) if x.lower() not in qw and x.lower() not in STOP]
        rows.append({"correct": t["correct"], "len": len(q.split()), "from_question": len(w & qw) / max(1, len(w)),
                     "names_candidate": bool(novel), "pos": k})
for c in (True, False):
    sub = [r for r in rows if r["correct"] == c]
    print(f"  {'correct' if c else 'wrong  '} runs: {len(sub):4d} queries | mean words {sum(r['len'] for r in sub) / len(sub):.1f} | "
          f"words copied from question {100 * sum(r['from_question'] for r in sub) / len(sub):.0f}% | "
          f"queries naming a candidate entity not in the question {pct(sum(r['names_candidate'] for r in sub), len(sub))}")
hit_q, miss_q = [], []
for t in T:
    for s in t["steps"]:
        if s["tool"] == "search":
            (hit_q if any(h["label"] in "GE" for h in s["hits"]) else miss_q).append(s["args"].get("query", ""))
print(f"  queries that surfaced >=1 evidence/gold doc: {pct(len(hit_q), len(hit_q) + len(miss_q))} of {len(hit_q) + len(miss_q)}")
print(f"  mean words: hitting queries {sum(len(q.split()) for q in hit_q) / max(1, len(hit_q)):.1f}, missing queries {sum(len(q.split()) for q in miss_q) / max(1, len(miss_q)):.1f}")
qs_has_quote = lambda qs: sum('"' in q for q in qs) / max(1, len(qs))
print(f"  quoted-phrase queries: hitting {100 * qs_has_quote(hit_q):.0f}%, missing {100 * qs_has_quote(miss_q):.0f}%")
yr = lambda qs: sum(bool(re.search(r"\b(19|20)\d\d\b", q)) for q in qs) / max(1, len(qs))
print(f"  queries containing a year: hitting {100 * yr(hit_q):.0f}%, missing {100 * yr(miss_q):.0f}%")

print("=" * 80, "\nQ3-quant. Thinking volume")
think = [(t["correct"], len(s["reasoning"])) for t in T for s in t["steps"]]
for c in (True, False):
    v = sorted(x for cc, x in think if cc == c)
    print(f"  {'correct' if c else 'wrong  '} runs: thinking chars per step median {v[len(v) // 2]}, p90 {v[9 * len(v) // 10]}")

print("=" * 80, "\nQ11. Is its stated confidence calibrated?")
bins = defaultdict(list)
for t in T:
    try:
        c = float(t["confidence"])
    except ValueError:
        bins["none"].append(t["correct"])
        continue
    bins["0-30" if c < 30 else "30-60" if c < 60 else "60-85" if c < 85 else "85-100"].append(t["correct"])
for b in ("0-30", "30-60", "60-85", "85-100", "none"):
    v = bins.get(b, [])
    print(f"  stated confidence {b:7s}: {len(v):3d} questions, actually correct {pct(sum(v), len(v))}")

if other_runs:
    print("=" * 80, "\nQ12. Same model, same questions, different runs: how much is luck?")
    res = {}
    for name, path in other_runs.items():
        res[name] = {r["query_id"]: r.get("judge_correct") == "True" for r in csv.DictReader(open(path))}
    common = set.intersection(*(set(v) for v in res.values()))
    for name, v in res.items():
        print(f"  {name:28s} {sum(v[q] for q in common)}/{len(common)} correct")
    union = sum(any(v[q] for v in res.values()) for q in common)
    inter = sum(all(v[q] for v in res.values()) for q in common)
    print(f"  solved in ANY run: {union}/{len(common)} | solved in EVERY run: {inter}/{len(common)} | never solved: {len(common) - union}")
