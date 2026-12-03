"""Failure analysis for DR Tulu-harness runs: gold/evidence docs surfaced by search, opened by browse, end states."""
import json, re, sys
from collections import Counter, defaultdict

traj, graded, corpus, qrel_dir = sys.argv[1:5]
G = {r["qid"]: r for r in json.load(open(graded))}
def qrels(p):
    d = defaultdict(set)
    for l in open(p):
        q, _, doc, rel = l.split()
        if int(rel) > 0: d[q].add(doc)
    return d
gold, evid = qrels(f"{qrel_dir}/qrel_golds.txt"), qrels(f"{qrel_dir}/qrel_evidence.txt")
need = {d for q in G for d in gold[q] | evid[q]}
url2doc = {}
for l in open(corpus):
    r = json.loads(l)
    if r["docid"] in need: url2doc[r["url"]] = r["docid"]

rows = []
for line in open(traj):
    rec = json.loads(line); t = rec["payload"]; q = str(rec["question_id"])
    seen_urls, opened = [], []
    for n in t.get("nodes") or []:
        m = n.get("message") or {}
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or tc
            if f.get("name") == "webterminal":
                a = f.get("arguments"); a = json.loads(a) if isinstance(a, str) else (a or {})
                u = re.search(r"browse\s+(\S+)", str(a.get("command", "")))
                if u: opened.append(u.group(1))
        if m.get("role") == "tool":
            c = m.get("content")
            c = c if isinstance(c, str) else json.dumps(c)
            seen_urls += re.findall(r'"(?:url|link)"\s*:\s*"([^"]+)"', c) + re.findall(r"Source:\s*(\S+)", c)
    seen = {url2doc[u] for u in seen_urls if u in url2doc}
    op = {url2doc[u] for u in opened if u in url2doc}
    g = G[q]
    rows.append({"qid": q, "correct": g["correct"], "stop": g["stop_condition"], "answered": bool(g["response"].strip()),
                 "gold_seen": bool(gold[q] & seen), "evid_seen": bool((gold[q] | evid[q]) & seen),
                 "gold_opened": bool(gold[q] & op), "n_search": g["tool_calls"].get("search", 0),
                 "n_browse": g["tool_calls"].get("webterminal", 0), "pred": g.get("extracted"), "answer": None})
n = len(rows); W = [r for r in rows if not r["correct"]]
print(f"correct {n-len(W)}/{n}")
def cat(r):
    if not r["answered"]: return "no final answer"
    if not r["evid_seen"]: return "never saw any evidence doc"
    if not r["gold_seen"]: return "saw evidence, never the gold doc"
    if not r["gold_opened"]: return "gold shown in search, never opened"
    return "opened the gold doc, answered wrong"
print("failure categories:", dict(Counter(cat(r) for r in W).most_common()))
for c in (True, False):
    s = [r for r in rows if r["correct"] == c]
    print(f"{'correct' if c else 'wrong  '}: gold seen {sum(r['gold_seen'] for r in s)}/{len(s)} | gold opened {sum(r['gold_opened'] for r in s)} | "
          f"searches/q {sum(r['n_search'] for r in s)/len(s):.0f} | browses/q {sum(r['n_browse'] for r in s)/len(s):.0f}")
print("gold seen -> correct:", sum(r["correct"] for r in rows if r["gold_seen"]), "/", sum(r["gold_seen"] for r in rows),
      "| gold never seen -> correct:", sum(r["correct"] for r in rows if not r["gold_seen"]), "/", sum(not r["gold_seen"] for r in rows))
json.dump(rows, open(graded.replace(".graded.json", ".failcats.json"), "w"), indent=1)
for r in W:
    print(f"  q{r['qid']:>5} {cat(r):38s} searches {r['n_search']:3d} browses {r['n_browse']:3d} stop={r['stop']} pred={str(r['pred'])[:50]!r}")
