import glob, json, sys
root = sys.argv[1] if len(sys.argv) > 1 else "runs/ours/qwen35_4b_s30"
first = True
for f in sorted(glob.glob(root + "/*/agent/browsecomp_plus/*/*/rows.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    if first:
        print("fields:", sorted(k for k in rows[0] if any(x in k for x in ("search", "step", "call", "token", "time", "tool", "evid"))))
        first = False
    print("==", f.split("/")[len(root.split("/"))])
    for r in sorted(rows, key=lambda r: r["instance_id"]):
        g = r.get
        print("  %5s correct=%-5s steps=%s llm_calls=%s read_tok=%s gen_tok=%s" % (
            r["instance_id"].split("__")[-1], g("judge_correct_officialbcp"), g("n_steps"), g("llm_calls"),
            g("read_tokens"), g("completion_tokens")),
            {k: g(k) for k in r if ("search" in k or "tool" in k or "evid" in k or "time" in k or k.startswith("t_")) and not isinstance(g(k), (list, dict))})
