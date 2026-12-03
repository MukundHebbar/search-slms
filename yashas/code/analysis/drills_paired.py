import json, sys
R = json.load(open(sys.argv[1]))
D2 = R["drill2"]
print("DRILL 2 (queries): parse rate and hit rate among parsed")
for c in ("none", "unpriv", "priv_raw", "priv"):
    v = [it[c] for it in D2 if c in it]
    p = [x for x in v if x["parsed"]]
    print(f"  {c:9s} parsed {len(p)}/{len(v)} | hit among parsed {sum(x['hit'] for x in p)}/{len(p)} | "
          f"per-query hit {sum(sum(x['per_query']) for x in p)}/{sum(len(x['per_query']) for x in p)}")
print("  paired (both parsed):")
for c in ("unpriv", "priv_raw", "priv"):
    both = [it for it in D2 if it["none"]["parsed"] and it[c]["parsed"]]
    print(f"    {c:9s} n={len(both)} none hit {sum(it['none']['hit'] for it in both)} vs {c} hit {sum(it[c]['hit'] for it in both)}")
th = R["teacher_hindsight"]
print(f"\nteacher hindsight: {sum(x['hit'] for x in th)}/{len(th)} answer-free queries hit evidence; "
      f"never-found questions {sum(x['hit'] for x in th if x['never_found'])}/{sum(1 for x in th if x['never_found'])}")
for x in th[:10]:
    print("  ", "HIT " if x["hit"] else "miss", "|", x["better_query"][:120])
for name in ("d1_train0", "d2_train1"):
    print(f"\nsample kept lessons ({name}):")
    for l in R["pools"][name]["priv"][:4]:
        print("  -", l["trigger"][:140], "=>", l["lesson"][:220])
