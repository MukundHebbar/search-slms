"""Extract final answers from DR Tulu 2 trajectories with their own rule (drtulu2.eval.grade.terminal_response):
the last sampled assistant turn, only if it has no tool calls; otherwise no answer."""
import json, sys
from collections import Counter

traj_path, out_path = sys.argv[1:3]
out = []
for line in open(traj_path):
    rec = json.loads(line)
    t = rec["payload"]
    nodes = t.get("nodes") or []
    sampled = [(i, n) for i, n in enumerate(nodes) if n.get("sampled")]
    index, node = sampled[-1] if sampled else (None, {})
    msg = node.get("message") or {}
    calls = [c for c in t.get("calls", []) if index is not None and c.get("node") == index]
    call = calls[-1] if calls else {}
    final_turn = bool(sampled and msg.get("role") == "assistant" and not msg.get("tool_calls"))
    content = msg.get("content") or ""
    counts = Counter()
    for n in nodes:
        for tc in (n.get("message") or {}).get("tool_calls") or []:
            counts[(tc.get("function") or tc).get("name", "unknown")] += 1
    usage = [c.get("usage") or {} for c in t.get("calls", [])]
    out.append({"qid": str(rec["question_id"]), "response": content if final_turn else "",
                "finish_reason": call.get("finish_reason"), "stop_condition": t.get("stop_condition"),
                "ok": t.get("ok"), "errors": len(t.get("errors") or []), "tool_calls": dict(counts),
                "turns": len(sampled), "model_calls": len(t.get("calls", [])),
                "gen_seconds": (t.get("timing") or {}).get("generation", {}).get("end")})
json.dump(out, open(out_path, "w"), indent=1)
print(len(out), "records;", sum(bool(r["response"].strip()) for r in out), "with a final answer;",
      "stop conditions", dict(Counter(r["stop_condition"] for r in out)))
