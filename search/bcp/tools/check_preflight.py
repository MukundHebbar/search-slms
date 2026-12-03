#!/usr/bin/env python
"""Assert the expectations of tools/preflight_mock.sh and report history truncation at a 100-call cap.

Writes PREFLIGHT_DIR/preflight.json and prints one PASS/FAIL line per check. Exit 1 on any failure.
"""
import gzip
import json
import re
import sys
import tempfile
from pathlib import Path

P = Path(sys.argv[1])
RESULTS, NOTES = [], {}


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""), flush=True)


def jl(paths):
    return [json.loads(line) for p in paths for line in open(p, encoding="utf-8") if line.strip()]


def load(cond):
    d = P / cond
    qs = jl(sorted(d.glob("questions*.jsonl")))
    final = {}
    for q in qs:
        if q["status"] != "infra_error_retrying":
            final[q["qid"]] = q
    calls, tools = jl(sorted(d.glob("calls*.jsonl"))), jl(sorted(d.glob("tools*.jsonl")))
    cfgs = [json.loads(p.read_text()) for p in sorted(d.glob("run_config*.json"))]
    return d, qs, final, calls, tools, cfgs


def of(rows, q):
    return [r for r in rows if r.get("qid") == q["qid"] and r.get("attempt") == q["attempt"]]


sc = json.loads((P / "data/scenarios.json").read_text())
a_ids = json.loads((P / "data/manifest.json").read_text())["query_ids"]  # condition A's questions
d, qs, final, calls, tools, cfgs = load("c100")
mock = jl([P / "mock_llm_requests.jsonl"])

# 1. tools
check("only the search tool is registered (driver, both caps)",
      all(c["tools"] == ["search-server-search"] for c in cfgs + load("c7")[5]),
      str(sorted({tuple(c["tools"]) for c in cfgs})))
offered = {tuple(m["tools_offered"]) for m in mock}
check("only the search tool is offered to the model (every request)", offered == {("search-server-search",)}, str(offered))

# 2. routing
# a forced request has no result for its newest search by design (Tongyi: the instruction takes its place);
# its shape is checked in section 8
bad_mock = [m for m in mock if m["routing_ok"] is False and not m.get("forced")]
check("each search result reaches the conversation that asked (mock server view)",
      not bad_mock and any(m["routing_ok"] for m in mock), f"{sum(1 for m in mock if m['routing_ok'])} ok, {len(bad_mock)} bad")
bad_raw, n_pairs = [], 0
for rp in sorted((d / "raw").glob("run_*.json.gz")):
    with gzip.open(rp, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    resp = raw["response"]
    for i, m in enumerate(resp):
        if m.get("role") == "function" and i > 0 and resp[i - 1].get("function_call"):
            n_pairs += 1
            args = resp[i - 1]["function_call"].get("arguments") or ""
            asked = re.search(r"qid=(\S+?) step=(\d+)", args)
            got = set(re.findall(r"ECHO qid=(\S+?) step=(\d+)", m.get("content") or ""))
            if "RAISE" in args:
                continue
            if not asked or got != {asked.groups()} or asked.group(1) != raw["qid"]:
                bad_raw.append((raw["qid"], i))
check("each search result is fed back after its own call, in its own trajectory (driver view)",
      n_pairs > 0 and not bad_raw, f"{n_pairs} call/result pairs, {len(bad_raw)} mismatched")

# 3. cap, model calls and search calls counted separately
def cnt(cond, q):
    _, _, fin, cl, tl, _ = load(cond)
    x = fin[q]
    return x, len(of(cl, x)), len(of(tl, x))


for cond, cap, forever in (("c100", 100, ("9001", "9002", "9003", "9004")), ("c7", 7, ("9001", "9002"))):
    rows = [cnt(cond, q) for q in forever]
    ok = all(x["end_reason"] == "call_cap" and x["n_llm_calls"] == cap == nc and x["n_search"] == cap == nt
             and x["max_llm_calls"] == cap for x, nc, nt in rows)
    check(f"cap {cap}: always-search questions stop at exactly {cap} model calls and {cap} searches",
          ok, "; ".join(f"{x['qid']}: {x['end_reason']} calls={nc} searches={nt}" for x, nc, nt in rows))
x, nc, nt = cnt("c7", "9005")
check("cap 7: a question answering on call 3 is unaffected", x["end_reason"] == "final_answer" and nc == 3 and nt == 2,
      f"{x['end_reason']} calls={nc} searches={nt}")
x, nc, nt = cnt("c100", "9008")
check("model calls and search calls are recorded separately", nc == 1 and nt == 0 and final["9005"]["n_llm_calls"] == 3
      and final["9005"]["n_search"] == 2, f"9008 calls={nc} searches={nt}; 9005 calls=3 searches=2")
mm = (P / "mismatch_exit.txt").read_text().strip()
check("a --max-llm-calls that Qwen-Agent did not get refuses to run",
      mm != "mismatch exit 0" and "expected 20" in (P / "logs/mismatch.log").read_text(), mm)

# 4. end reasons, one final record per query id
expect = {"9005": "final_answer", "9006": "final_answer", "9007": "final_answer", "9008": "final_answer",
          "9009": "output_truncated", "9010": "no_answer", "9011": "server_context_error", "9012": "final_answer",
          "9013": "tool_error", "9014": "final_answer", "9015": "final_answer", "9016": "tool_call_parse_error"}
wrong = {q: final[q]["end_reason"] for q, e in expect.items() if final.get(q, {}).get("end_reason") != e}
check("each scripted ending gets its end reason", not wrong, f"wrong: {wrong}" if wrong else f"{len(expect)} as scripted")
check("the tool error is counted and the question still answers", final["9012"]["n_tool_errors"] >= 1, str(final["9012"]["n_tool_errors"]))
att = [q for q in qs if q["qid"] == "9013"]
check("a hung search is retried once, then ends as tool_error",
      [q["status"] for q in att] == ["infra_error_retrying", "infra_error"], str([(q["status"], q["end_reason"]) for q in att]))
trajs = {p.stem[4:] for p in (d / "trajectories").glob("run_*.json")}
check("one final record and one trajectory per query id", set(final) == set(a_ids) == trajs, f"{len(final)} records, {len(trajs)} trajectories, {len(a_ids)} planned")
with gzip.open(d / "raw" / f"run_9016.a{final['9016']['attempt']}.json.gz", "rt") as f:
    last = json.load(f)["calls"][-1]
check("a call cut short by a parser crash keeps its partial text in raw/",
      last.get("partial") and '"arguments"' in (last.get("content") or ""), str({k: last.get(k) for k in ("call", "partial")}))
raws = {p.name for p in (d / "raw").glob("*.json.gz")}
check("raw responses saved for every attempt", all(f"run_{q['qid']}.a{q['attempt']}.json.gz" in raws for q in qs), f"{len(raws)} files, {len(qs)} attempts")

# 5. writer: reasoning-plus-answer
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
import run_answers as ra  # noqa: E402
import qwen_client  # noqa: E402

msg = [{"role": "assistant", "reasoning_content": "thinking about it", "content": "Explanation: x [1]\nExact Answer: Y\nConfidence: 50%"}]
with tempfile.TemporaryDirectory() as t:
    qwen_client._persist_response(t, {}, msg, query_id="u1")
    up = json.loads(next(Path(t).glob("run_*.json")).read_text())
    td = Path(t) / "traj"
    td.mkdir()
    fixed = ra.persist(td, {}, msg, "u1", None)
check("pinned writer bug reproduced: reasoning+answer message -> 'completed' with no answer entry",
      up["status"] == "completed" and [r["type"] for r in up["result"]] == ["reasoning"], str([r["type"] for r in up["result"]]))
check("runner's writer keeps the answer of a reasoning+answer message",
      fixed["status"] == "completed" and fixed["result"][-1] == {"type": "output_text", "tool_name": None, "arguments": None,
                                                                  "output": msg[0]["content"]}
      and fixed["metadata"]["unfixed_writer_differs"] and fixed["metadata"]["writer_check"] == "ok",
      str([r["type"] for r in fixed["result"]]))
answered = [q for q, e in expect.items() if e == "final_answer"]
bad = []
for q in answered:
    tr = json.loads((d / "trajectories" / f"run_{q}.json").read_text())
    with gzip.open(d / "raw" / f"run_{q}.a{final[q]['attempt']}.json.gz", "rt") as f:
        raw = json.load(f)
    last = raw["calls"][-1]
    saved = tr["result"][-1]["output"] if tr["result"][-1]["type"] == "output_text" else None
    if not (saved and saved == (last["content"] or "").strip() and last["reasoning"] and f"ANSWER-{q}" in saved
            and tr["metadata"]["writer_check"] == "ok"):
        bad.append(q)
check("live runs: the final message carried reasoning and answer, and the saved answer equals the model's raw text",
      not bad, f"{len(answered) - len(bad)}/{len(answered)} ok" + (f", bad {bad}" if bad else ""))
NOTES["unfixed_writer_would_differ_live"] = sum(1 for q in final.values() if q.get("unfixed_writer_differs"))

# 6. judge: answers intact, reconciliation
prompts = [json.loads(x)["prompt"] for x in open(P / "judge_prompts.jsonl")]
missing = []
for q in answered:
    tr = json.loads((d / "trajectories" / f"run_{q}.json").read_text())
    if not any(tr["result"][-1]["output"] in p for p in prompts):
        missing.append(q)
check("every final answer reaches the judge prompt intact", not missing, f"missing {missing}" if missing else f"{len(answered)} answers")
jt = json.loads((P / "judge_timing.json").read_text())
rec = next(iter(jt["reconcile"].values()))
check("judge reconciliation re-judges a failed batch and an unparsable verdict",
      len(rec["failures_by_round"]) >= 2 and rec["failures_by_round"][0] and not rec["final_failures"],
      f"failures by round: {[len(r) for r in rec['failures_by_round']]}")
S = json.loads((d / "score.json").read_text())
check("scorer: all ids accounted, pass@1 over the full manifest, no judge failures, no issues",
      S["accounted"] == len(a_ids) and abs(S["pass_at_1"] - len(answered) / len(a_ids)) < 1e-9 and S["judge"]["judge_failure"] == 0
      and not S["issues"], f"accounted {S['accounted']}/{len(a_ids)}, pass@1 {S['pass_at_1']:.3f}, issues {S['issues'][:3]}")

# 7. history truncation at a 100-call cap (official Qwen-Agent), observed by driver and by server
trunc = {}
for q in ("9001", "9002", "9003", "9004"):
    cs = sorted(of(calls, final[q]), key=lambda c: c["call"])
    first = {}
    for m in mock:  # the cap-100 run comes first in the log; later runs reuse some query ids
        if m["qid"] == q:
            first.setdefault(m["step"], m)
    ms = [first[k] for k in sorted(first)]
    agree = all(c["hist"]["question_intact"] == m["question_present"] for c, m in zip(cs, ms))
    est = [m["prompt_tokens_est"] for m in ms]
    trunc[q] = {
        "first_truncated_call": next((c["call"] for c in cs if c["hist"]["truncated"]), None),
        "first_call_without_full_question": next((c["call"] for c in cs if not c["hist"]["question_intact"]), None),
        "calls_without_full_question": sum(1 for c in cs if not c["hist"]["question_intact"]),
        "tool_results_cut_at_last_call": cs[-1]["hist"]["tool_responses_cut"],
        "tool_results_sent_at_last_call": cs[-1]["hist"]["tool_responses_sent"],
        "prompt_tokens_est_at_call": {k: est[k - 1] for k in (10, 20, 30, 40, 60, 80, 100) if k <= len(est)},
        "first_call_over_121072_tokens": next((i + 1 for i, e in enumerate(est) if e > 121072), None),
        "driver_and_server_agree_on_question": agree,
    }
NOTES["truncation_cap100_official"] = trunc
check("driver's truncation record matches what the server received", all(v["driver_and_server_agree_on_question"] for v in trunc.values()))
print(json.dumps(trunc, indent=1))

# 8. token limit with a forced final answer; Qwen-Agent's trimming off (conditions F, F2, F')
LIMIT = 12000
dF, qsF, finF, callsF, toolsF, cfgF = load("cF")
expF = {"9101": "forced_answer", "9102": "final_answer", "9103": "forced_no_answer", "9104": "forced_no_answer"}
wrong = {q: finF.get(q, {}).get("end_reason") for q, e in expF.items() if finF.get(q, {}).get("end_reason") != e}
check("forced answer: each scripted ending gets its end reason", not wrong,
      f"wrong: {wrong}" if wrong else "answer after forcing, own answer before the limit, ignored instruction, cut-off reply")
check("forced answer: config records Qwen-Agent trimming off and the token limit",
      cfgF and all(c["qwen_agent_limits"]["input_trimming_at"] == "off" and c["force_answer"]["tokens"] == LIMIT
                   and "Exact Answer:" in c["force_answer"]["text"] for c in cfgF),
      str([(c["qwen_agent_limits"]["input_trimming_at"], (c["force_answer"] or {}).get("tokens")) for c in cfgF]))
detail, ok_time, ok_search = [], True, True
for q in ("9101", "9103", "9104"):
    x = finF[q]
    cs = sorted(of(callsF, x), key=lambda c: c["call"])
    before = [c["usage"]["prompt_tokens"] for c in cs[:-1]]
    actual = cs[-1]["usage"]["prompt_tokens"] if cs[-1].get("usage") else None
    # the estimate is the prompt the loop would have sent; the forced prompt lacks the withheld newest result
    sent_est = x["forced_est_prompt_tokens"] - (x["forced_withheld_tokens"] or 0)
    ok_time &= (x["forced_at_call"] == len(cs) and all(p < LIMIT for p in before) and x["forced_est_prompt_tokens"] >= LIMIT
                and x["forced_withheld_results"] == 1 and x["forced_withheld_tokens"] > 0
                and actual is not None and abs(actual - sent_est) <= 0.1 * actual)
    ok_search &= x["n_search"] == len(of(toolsF, x)) == len(cs) - 1
    detail.append(f"{q}: forced at call {x['forced_at_call']}, estimate {x['forced_est_prompt_tokens']} "
                  f"(minus withheld result {x['forced_withheld_tokens']}) vs sent {actual}, "
                  f"earlier prompts max {max(before)}, searches {x['n_search']}")
check("forced answer: triggered on the first call whose prompt reaches the limit; estimate (less the withheld result) "
      "within 10% of the sent prompt", ok_time, "; ".join(detail))
check("forced answer: no search runs after the instruction, even when the model asks for one", ok_search, "; ".join(detail))
first = {}
for m in mock:
    first.setdefault((m["qid"], m["step"]), m)
bad = []
for q in ("9101", "9103", "9104"):
    fr = [m for m in mock if m["qid"] == q and m.get("forced")]
    if len(fr) != 1:
        bad.append(f"{q}: {len(fr)} forced requests")
        continue
    f_, prev = fr[0], first.get((q, fr[0]["step"] - 1))
    # Tongyi: previous request + the newest search request, then the instruction in place of its result
    if not (prev and f_["msg_sig"][:len(prev["msg_sig"])] == prev["msg_sig"] and len(f_["msg_sig"]) == len(prev["msg_sig"]) + 2
            and f_["question_present"] and f_["tools_offered"] == ["search-server-search"]
            and f_["n_tool_responses"] == prev["n_tool_responses"]
            and f_["tool_response_chars"] == prev["tool_response_chars"] and not f_["force_text_in_tool_response"]):
        bad.append(q)
check("forced request = the previous request, the newest search request, then the instruction as a user message "
      "in place of its result (question, tools, every earlier result intact)", not bad,
      f"bad {bad}" if bad else "3 forced requests")
tr = json.loads((dF / "trajectories" / "run_9101.json").read_text())
with gzip.open(dF / "raw" / f"run_9101.a{finF['9101']['attempt']}.json.gz", "rt") as f:
    raw = json.load(f)
resp = raw["response"]
iu = max(i for i, m in enumerate(resp) if m.get("role") == "user")
check("forced answer saved intact; the writer and raw/ keep the withheld result, then the instruction as a user turn",
      tr["result"][-1]["type"] == "output_text" and tr["result"][-1]["output"] == (raw["calls"][-1]["content"] or "").strip()
      and "ANSWER-9101" in tr["result"][-1]["output"] and "You have now reached" in str(resp[iu]["content"])
      and resp[iu - 1].get("role") == "function" and all(m.get("role") == "assistant" for m in resp[iu + 1:])
      and not any("You have now reached" in str(m.get("content")) for m in resp if m.get("role") == "function"),
      tr["result"][-1]["output"][:60])
hF = [c.get("hist") or {} for c in callsF]
check("forced-answer run: no history truncation, question intact in every request",
      hF and not any(h.get("truncated") for h in hF) and all(m["question_present"] for m in mock if m["qid"] in expF),
      f"{len(hF)} calls")
d2, _, fin2, calls2, _, cfg2 = load("cF2")
x = fin2.get("9105", {})
c2 = sorted(of(calls2, x), key=lambda c: c["call"]) if x else []
m2 = [first[("9105", k)] for k in range(1, 31) if ("9105", k) in first]
check("trimming off: a conversation past 58K tokens (where Qwen-Agent would trim) reaches the model whole",
      x.get("end_reason") == "final_answer" and len(c2) == 30 and not any((c.get("hist") or {}).get("truncated") for c in c2)
      and m2 and m2[-1]["content_tokens"] > 58000 and all(m["question_present"] for m in m2)
      and len(m2[-1]["tool_response_chars"]) == 29 and min(m2[-1]["tool_response_chars"]) >= 0.98 * max(m2[-1]["tool_response_chars"]),
      f"{x.get('end_reason')}, {len(c2)} calls, last prompt ~{m2[-1]['content_tokens'] if m2 else None} content tokens, "
      f"{m2[-1]['n_tool_responses'] if m2 else None} results sent")
tt = (P / "trim_on_exit.txt").read_text().strip()
check("--force-answer-tokens with Qwen-Agent's trimming still on refuses to run",
      tt != "trimming-on exit 0" and "needs Qwen-Agent's input trimming off" in (P / "logs/trim_on.log").read_text(), tt)
SF = json.loads((dF / "score.json").read_text())
check("scorer: forced answers counted apart, all ids accounted, no issues",
      SF["accounted"] == 4 and SF["forced"] == 3 and SF["forced_answered"] == 1 and SF["answered_unforced"] == 1
      and SF["end_reasons"].get("forced_no_answer") == 2 and not SF["issues"],
      f"forced {SF['forced']}, answered {SF['forced_answered']}, own {SF['answered_unforced']}, issues {SF['issues'][:2]}")

(P / "preflight.json").write_text(json.dumps({"checks": RESULTS, "notes": NOTES}, indent=2))
fails = [r for r in RESULTS if not r["ok"]]
print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")
sys.exit(1 if fails else 0)
