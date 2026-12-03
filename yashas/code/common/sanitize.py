"""Build shareable result summaries: per-question IDs, booleans and numbers only (no question, answer,
query, document or trajectory text), following the repo rule that nothing may quote BrowseComp-Plus."""
import json, os, sys
from collections import Counter

H = os.path.expanduser("~/browsecomp")
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
SAFE = (bool, int, float, type(None))


def keep(d, fields):
    out = {}
    for k in fields:
        v = d.get(k)
        if isinstance(v, SAFE):
            out[k] = v
        elif isinstance(v, dict) and all(isinstance(x, SAFE) for x in v.values()):
            out[k] = v
    return out


def dump(name, obj):
    json.dump(obj, open(f"{OUT}/{name}", "w"), indent=1, sort_keys=True)
    print("wrote", name)


# 1. our official-style harness: baseline vs learned briefing (50 questions), healthy harness (run2)
G = json.load(open(f"{H}/tts/run2/graded.json"))
dump("official_harness_9b_vs_briefing_50q.json", [
    {"qid": e["qid"], "cond": e["cond"], "end": e["end"], "searches": len(e["searches"]), "opened": len(e["opened"]),
     **keep(e, ["correct", "gold_seen", "evid_seen", "briefing_has_evidence", "calls", "prompt_tokens", "completion_tokens", "latency_s"])}
    for e in G])
mem = json.load(open(f"{H}/tts/run1/memory.json"))
dump("teacher_experimenter_memory.json", {"procedure": mem["procedure"], "train_briefing_hit": mem["train_briefing_hit"],
                                          "strategy_stats": mem["strategy_stats"], "train_qids": mem["train_qids"]})

# 2. Harness-Search re-implementation, 40 turns (hs1)
G = json.load(open(f"{H}/tts/hs1/graded.json"))
dump("harness_search_reimpl_40turns_50q.json", [
    {"qid": e["qid"], "end": e["end"], "searches": len(e["searches"]), "read": len(e["opened"]),
     "audits": len(e.get("audits", [])), **keep(e, ["correct", "gold_seen", "gold_curated", "turns", "llm_calls", "policy_truncated",
                                                     "prompt_tokens", "completion_tokens", "latency_s"])} for e in G])

# 3. DR Tulu harness: DR-Tulu2-4B and Qwen3.5-9B on Mukund's 100
for src, name in (("tulu4b_answers", "drtulu_harness_drtulu2_4b_100q.json"), ("qwen9b_tuluharness_answers", "drtulu_harness_qwen35_9b_100q.json")):
    G = json.load(open(f"{H}/drtulu/{src}.graded.json"))
    cats = {}
    if os.path.exists(f"{H}/drtulu/{src}.failcats.json"):
        cats = {r["qid"]: keep(r, ["gold_seen", "evid_seen", "gold_opened", "n_search", "n_browse", "answered"]) for r in json.load(open(f"{H}/drtulu/{src}.failcats.json"))}
    dump(name, [{"qid": r["qid"], "stop_condition": r["stop_condition"], "answered": bool(r["response"].strip()),
                 **keep(r, ["correct", "turns", "model_calls", "gen_seconds", "tool_calls"]), **cats.get(r["qid"], {})} for r in G])

# 4. audit of Mukund's r11 9B run: failure categories and embedding-space distances
rows = [json.loads(l) for l in open(f"{H}/analysis/r11_9b_rows.jsonl")]
dump("audit_r11_9b_rows.json", [{"qid": r["qid"], "bucket": r["bucket"][:2] if not r["correct"] else "OK",
                                 **keep(r, ["correct", "end", "n_search", "n_get", "latency_s", "n_gold", "n_evid", "gold_seen", "evid_seen",
                                            "gold_opened", "first_gold_search", "first_evid_search", "repeat_queries", "max_prompt_tokens"])} for r in rows])
A = json.load(open(f"{H}/analysis/embed_audit_r11.json"))
dump("audit_r11_embedding.json", {"validation": {"match": A["validation_match"], "n": A["validation_n"]},
                                  "questions": [{"qid": q["qid"], "agent_query_ranks": q["agent_query_ranks"], "clue_ranks": q["clue_ranks"],
                                                 "question_rank": q["question_rank"], "cluster": q["cluster"],
                                                 "seen_docs_nearest_evidence_rank": q["seen_docs_nearest_evidence_rank"]} for q in A["questions"]]})

# 5. privileged self-teaching drills: aggregate counts only
R = json.load(open(f"{H}/analysis/drills_r11/results.json"))
agg = {}
for cond in ("none", "unpriv", "priv_raw", "priv"):
    d1 = [it[cond] for it in R["drill1"] if cond in it]
    agg[f"drill1_{cond}"] = {k: sum(x[k] for x in d1) for k in ("tp", "fp", "fn", "tn")} | {"items": len(d1), "parsed": sum(x["parsed"] for x in d1)}
    d2 = [it[cond] for it in R["drill2"] if cond in it]
    agg[f"drill2_{cond}"] = {"items": len(d2), "parsed": sum(x["parsed"] for x in d2), "hit": sum(x["hit"] for x in d2)}
th = R["teacher_hindsight"]
agg["teacher_hindsight"] = {"n": len(th), "hit": sum(x["hit"] for x in th), "leaked": sum(x["leaked"] for x in th)}
agg["lessons"] = {k: {kk: len(vv) for kk, vv in v.items()} for k, v in R["pools"].items()}
dump("drills_summary.json", agg)
