import json, sys
cats = {r["qid"]: r for r in json.load(open(sys.argv[1]))}
G = {r["qid"]: r for r in json.load(open(sys.argv[2]))}
D = {str(d["query_id"]): d for d in map(json.loads, open(sys.argv[3]))}
def cat(r):
    if not r["answered"]: return "noans"
    if not r["evid_seen"]: return "noevid"
    if not r["gold_seen"]: return "nogold"
    if not r["gold_opened"]: return "shown_not_opened"
    return "opened_wrong"
for want in ("opened_wrong", "shown_not_opened"):
    print("=" * 30, want)
    for q, r in cats.items():
        if r["correct"] or cat(r) != want: continue
        resp = G[q]["response"]
        print(f"\nq{q} | gold: {D[q]['answer']!r} | pred: {str(G[q].get('extracted'))[:70]!r} | searches {r['n_search']} browses {r['n_browse']}")
        print("  Q:", D[q]["query"][:260].replace("\n", " "))
        print("  END OF ANSWER:", resp[-500:].replace("\n", " "))
