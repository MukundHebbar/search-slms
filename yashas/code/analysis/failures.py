"""Failure analysis of a BrowseComp-Plus run in Mukund's runner format (questions/tools .s*.jsonl
plus the evaluate_run.py judge CSV), joined with the official evidence and gold qrels.

usage: python3 failures.py RUN_DIR EVAL_DIR QRELS_DIR [OUT_JSONL]
"""
import ast
import csv
import glob
import json
import re
import sys
from collections import Counter, defaultdict

run_dir, eval_dir, qrels_dir = sys.argv[1:4]
out_path = sys.argv[4] if len(sys.argv) > 4 else None


def qrels(path):
    d = defaultdict(set)
    for line in open(path):
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            d[qid].add(docid)
    return d


evidence = qrels(f"{qrels_dir}/qrel_evidence.txt")
gold = qrels(f"{qrels_dir}/qrel_golds.txt")

# last attempt per question
questions = {}
for f in sorted(glob.glob(f"{run_dir}/questions.s*.jsonl")):
    for line in open(f):
        q = json.loads(line)
        if q["qid"] not in questions or int(q["attempt"]) > int(questions[q["qid"]]["attempt"]):
            questions[q["qid"]] = q

tools = defaultdict(list)
for f in sorted(glob.glob(f"{run_dir}/tools.s*.jsonl")):
    for line in open(f):
        t = json.loads(line)
        if t["qid"] in questions and t["attempt"] == questions[t["qid"]]["attempt"]:
            tools[t["qid"]].append(t)

judge = {}
for row in csv.DictReader(open(f"{eval_dir}/detailed_judge_results.csv")):
    judge[row["query_id"]] = row


def as_list(v):
    if isinstance(v, str):
        v = ast.literal_eval(v) if v.strip() else []
    return [str(x) for x in v or []]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


rows = []
for qid, q in questions.items():
    ts = sorted(tools[qid], key=lambda t: int(t["idx"]))
    E, G = evidence.get(qid, set()), gold.get(qid, set())
    seen, opened, queries = [], [], []
    first_gold = first_evid = None
    n_search = 0
    for t in ts:
        try:
            args = json.loads(t["args"])
        except Exception:
            args = {}
        if t["tool"].endswith("search"):
            n_search += 1
            queries.append(str(args.get("query", "")))
            docs = as_list(t.get("docids", []))
            seen.extend(docs)
            if first_gold is None and G & set(docs):
                first_gold = n_search
            if first_evid is None and E & set(docs):
                first_evid = n_search
        elif t["tool"].endswith("get_document"):
            opened.append(str(args.get("docid", "")))
    seen_set = set(seen)
    # a query counts as a repeat when it shares >= 70% of its words with an earlier query
    repeats = 0
    for i, qq in enumerate(queries):
        w = words(qq)
        if w and any(len(w & words(p)) / max(1, len(w | words(p))) >= 0.7 for p in queries[:i]):
            repeats += 1
    j = judge.get(qid, {})
    correct = j.get("judge_correct") == "True"
    rows.append({
        "qid": qid, "correct": correct, "end": q["end_reason"], "status": q["status"],
        "n_search": n_search, "n_get": len(opened), "latency_s": float(q["latency_s"]),
        "n_gold": len(G), "n_evid": len(E),
        "gold_seen": len(G & seen_set), "evid_seen": len(E & seen_set),
        "gold_opened": len(G & set(opened)),
        "first_gold_search": first_gold, "first_evid_search": first_evid,
        "unique_docs_seen": len(seen_set), "repeat_queries": repeats,
        "max_prompt_tokens": int(q.get("max_prompt_tokens") or 0),
        "pred": j.get("predicted_answer", ""), "answer": j.get("correct_answer", ""),
        "confidence": j.get("confidence", ""),
    })

n = len(rows)
acc = sum(r["correct"] for r in rows)
print(f"questions {n}, correct {acc} ({100 * acc / n:.0f}%)")
print("end reasons:", dict(Counter(r["end"] for r in rows)))
print("accuracy by end reason:", {e: f"{sum(r['correct'] for r in rows if r['end'] == e)}/{sum(r['end'] == e for r in rows)}" for e in sorted({r['end'] for r in rows})})


def bucket(r):
    if r["correct"]:
        return "correct"
    if r["gold_seen"] == 0 and r["evid_seen"] == 0:
        return "W1 never saw any evidence/gold doc"
    if r["gold_seen"] == 0:
        return "W2 saw some evidence, never the gold doc"
    return "W3 saw the gold doc, still wrong"


for r in rows:
    r["bucket"] = bucket(r)
print("\nbuckets:")
for b, c in sorted(Counter(r["bucket"] for r in rows).items()):
    sub = [r for r in rows if r["bucket"] == b]
    ends = Counter(r["end"] for r in sub)
    print(f"  {b:42s} {c:3d}   ends={dict(ends)}   mean searches={sum(r['n_search'] for r in sub) / c:.1f}   mean gets={sum(r['n_get'] for r in sub) / c:.1f}")

print("\ngold doc seen vs correct:")
for seen in (True, False):
    sub = [r for r in rows if (r["gold_seen"] > 0) == seen]
    if sub:
        print(f"  gold seen={seen!s:5}: {len(sub)} questions, {sum(r['correct'] for r in sub)} correct")
w3 = [r for r in rows if r["bucket"].startswith("W3")]
if w3:
    print(f"  W3: gold doc opened with get_document in {sum(r['gold_opened'] > 0 for r in w3)}/{len(w3)}; "
          f"median first gold hit at search #{sorted(r['first_gold_search'] for r in w3)[len(w3) // 2]}; "
          f"mean searches after first gold hit {sum(r['n_search'] - r['first_gold_search'] for r in w3) / len(w3):.1f}")
cg = [r for r in rows if r["correct"] and r["first_gold_search"]]
if cg:
    print(f"  correct: median first gold hit at search #{sorted(r['first_gold_search'] for r in cg)[len(cg) // 2]}, "
          f"gold opened in {sum(r['gold_opened'] > 0 for r in cg)}/{len([r for r in rows if r['correct']])}")

print("\nsearch effort vs outcome:")
for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 101)):
    sub = [r for r in rows if lo <= r["n_search"] < hi]
    if sub:
        print(f"  {lo:2d}-{hi - 1:3d} searches: {len(sub):3d} questions, accuracy {100 * sum(r['correct'] for r in sub) / len(sub):.0f}%")
print(f"\nrepeat queries (>=70% word overlap with an earlier query): {sum(r['repeat_queries'] for r in rows)} of {sum(r['n_search'] for r in rows)} searches; "
      f"correct mean {sum(r['repeat_queries'] for r in rows if r['correct']) / max(1, acc):.1f}/q, wrong mean {sum(r['repeat_queries'] for r in rows if not r['correct']) / max(1, n - acc):.1f}/q")
lat = sorted(r["latency_s"] for r in rows)
print(f"latency: median {lat[n // 2]:.0f}s, p90 {lat[int(n * .9)]:.0f}s; correct mean {sum(r['latency_s'] for r in rows if r['correct']) / max(1, acc):.0f}s, wrong mean {sum(r['latency_s'] for r in rows if not r['correct']) / max(1, n - acc):.0f}s")

if out_path:
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
