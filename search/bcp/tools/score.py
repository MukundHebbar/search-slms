#!/usr/bin/env python
"""Score one answering run against its manifest, one record per query id, and compare runs.

  score.py run DIR --manifest M.json [--merge DIR2 ...] [--label L]
      DIR holds trajectories/, eval/, questions*.jsonl, calls*.jsonl, tools*.jsonl, run_config*.json,
      summary.json (a model dir of run r6, or a condition dir cN/ of later runs). --merge adds the logs of a
      recovery run for the query ids it ran (its records win). Writes DIR/outcomes.jsonl and DIR/score.json.
  score.py table OUT.md DIR=label [DIR=label ...]      side-by-side table of score.json files

Accounting is over the manifest, so nothing silently leaves the denominator: pass@1 = judged correct / 100.
Each query id gets one end reason: final_answer, forced_answer / forced_no_answer (runs with a token limit:
the limit was reached and the model was asked for its answer; it gave one / did not), call_cap,
output_truncated (the last call hit max_tokens),
no_answer, time_limit (a wall-clock limit with no forced-answer step, ArcticSwarm single agent),
server_context_error (vLLM rejected the prompt as too long), client_context_error (Qwen-Agent's
own limit), tool_error, tool_call_parse_error (Qwen-Agent's parser raised on the model's tool call),
infra_error, agent_error, or missing. Runs before r7 carry no end_reason, so it is
derived from the call log the same way. Judge outcome: judged, judge_failure (a completed answer without a
parsed verdict), or not_judged (no final answer; the official evaluator counts it wrong without judging).
Checks per id: saved answer == judge input, saved answer == raw final model text (when raw/ exists),
trajectory status agrees with the end reason.
"""
import argparse
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

def tool_kind(name: str) -> str:
    """'search-server-search' (BrowseComp-Plus MCP), 'browser.search' (i-DeepSearch) or 'web_search'
    (ArcticSwarm) -> 'search'."""
    return (name or "").removeprefix("search-server-").removeprefix("browser.").removeprefix("web_")


DOC_READS = {"get_document", "open", "fetch"}  # tools that show the model a document beyond the search snippet

CTX_ERR = re.compile(r"maximum context length|maximum model length|max_model_len|context length is|"
                     r"longer than the maximum|is too large", re.I)


def jl(paths):
    return [json.loads(line) for p in paths for line in open(p, encoding="utf-8") if line.strip()]


class Source:
    def __init__(self, d: Path):
        self.d = d
        self.questions = [q for q in jl(sorted(d.glob("questions*.jsonl"))) if q["status"] != "infra_error_retrying"]
        self.calls = jl(sorted(d.glob("calls*.jsonl")))
        self.tools = jl(sorted(d.glob("tools*.jsonl")))
        cfgs = [json.loads(p.read_text()) for p in sorted(d.glob("run_config*.json"))]
        cfg = cfgs[0] if cfgs else {}   # our runner records Qwen-Agent's limit; other agents record max_llm_calls
        self.cap = cfg.get("max_llm_calls") or (cfg.get("qwen_agent_limits") or {}).get("MAX_LLM_CALL_PER_RUN")
        self.final = {}
        for q in self.questions:
            self.final[q["qid"]] = q


def derive_end(q, traj, calls, cap):
    if (q or {}).get("time_limit_hit"):   # ArcticSwarm's wall-clock limit T
        done = bool(traj and traj.get("status") == "completed")
        if q.get("forced_at_call"):        # swarm: their staged wrap-up asked for the report
            return "forced_answer" if done else "forced_no_answer"
        return "final_answer" if done else "time_limit"   # single agent: no wrap-up step
    err = (q or {}).get("error") or (traj or {}).get("error")
    if err:
        if "ToolTimeout" in err:
            return "tool_error"
        if CTX_ERR.search(err):
            return "client_context_error" if "after keeping only the system message" in err else "server_context_error"
        return "infra_error" if (q or {}).get("status") == "infra_error" else "agent_error"
    if (q or {}).get("forced_at_call"):
        res = (traj or {}).get("result") or []
        ok = (traj or {}).get("status") == "completed" and res and res[-1].get("type") == "output_text" \
            and str(res[-1].get("output") or "").strip() and q.get("forced_outcome") == "answer"
        return "forced_answer" if ok else "forced_no_answer"
    if traj and traj.get("status") == "completed":
        return "final_answer"
    last = calls[-1] if calls else {}
    if last.get("finish_reason") == "length":
        return "output_truncated"
    if cap and len(calls) >= cap:
        return "call_cap"
    return "no_answer"


def dist(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": statistics.fmean(xs), "p50": statistics.median(xs), "max": max(xs), "sum": sum(xs)}


def score_run(d: Path, manifest: Path, merges: list[Path], label: str) -> dict:
    ids = [str(x) for x in json.loads(manifest.read_text())["query_ids"]]
    primary = Source(d)
    extra = [Source(m) for m in merges]
    rows, issues = [], []
    for qid in ids:
        src = next((s for s in reversed(extra) if qid in s.final), primary)
        q = src.final.get(qid)
        att = q["attempt"] if q else None
        calls = sorted((c for c in src.calls if c.get("qid") == qid and c.get("attempt") == att), key=lambda c: c["call"])
        tools = [t for t in src.tools if t.get("qid") == qid and t.get("attempt") == att]
        tp, ep = d / "trajectories" / f"run_{qid}.json", d / "eval" / f"run_{qid}_eval.json"
        traj = json.loads(tp.read_text()) if tp.exists() else None
        ev = json.loads(ep.read_text()) if ep.exists() else None
        res = (traj or {}).get("result") or []
        saved = res[-1]["output"] if res and res[-1].get("type") == "output_text" else ""
        derived = derive_end(q, traj, calls, src.cap) if traj else "missing"
        end = (q or {}).get("end_reason") or derived
        if q and q.get("end_reason") and q["end_reason"] != derived and not (
                q["end_reason"] == "tool_call_parse_error" and derived == "agent_error"):  # needs the traceback
            issues.append(f"{qid}: logged end_reason {q['end_reason']} != derived {derived}")
        completed = bool(traj and traj.get("status") == "completed" and saved.strip())
        if completed != (end in ("final_answer", "forced_answer")):
            issues.append(f"{qid}: trajectory status {traj and traj.get('status')} vs end_reason {end}")
        jr = (ev or {}).get("judge_result") or {}
        if not completed:
            judge = "not_judged"
        elif ev and ev.get("judge_response") and not jr.get("parse_error") and jr.get("correct") is not None:
            judge = "judged"
            if ev.get("response") != saved:
                issues.append(f"{qid}: judge input differs from saved answer")
        else:
            judge = "judge_failure"
        raw_final = None
        rp = src.d / "raw" / f"run_{qid}.a{att}.json.gz"
        if rp.exists():
            with gzip.open(rp, "rt", encoding="utf-8") as f:
                raw = json.load(f)
            last = (raw.get("calls") or [{}])[-1]
            raw_final = (last.get("content") or "").strip()
            if completed and raw_final != saved:
                issues.append(f"{qid}: saved answer differs from the model's raw final text")
        usage = [c.get("usage") or {} for c in calls]
        hist = [c.get("hist") or {} for c in calls]
        totals = not calls and q and "n_llm_calls" in q   # agents that log per-question totals only (ArcticSwarm)
        rows.append({
            "qid": qid, "end_reason": end, "judge": judge,
            "correct": bool(judge == "judged" and jr.get("correct") is True),
            "attempt": att, "source": str(src.d), "cap": src.cap,
            "n_llm_calls": q["n_llm_calls"] if totals else len(calls), "n_search": sum(1 for t in tools if tool_kind(t.get("tool")) == "search"),
            "n_doc_reads": sum(1 for t in tools if tool_kind(t.get("tool")) in DOC_READS),
            "n_tool_errors": sum(1 for t in tools if t.get("error") or t.get("tool_error_text")),
            "reached_cap": bool(src.cap and len(calls) >= src.cap),
            "prompt_tokens": q.get("prompt_tokens") if totals else sum(u.get("prompt_tokens") or 0 for u in usage),
            "completion_tokens": q.get("completion_tokens") if totals else sum(u.get("completion_tokens") or 0 for u in usage),
            "max_prompt_tokens": q.get("max_prompt_tokens") if totals else max((u.get("prompt_tokens") or 0 for u in usage), default=0),
            "calls_truncated_history": sum(1 for h in hist if h.get("truncated")),
            "calls_without_full_question": sum(1 for h in hist if h and not h.get("question_intact", True)),
            "latency_s": (q or {}).get("latency_s"),
            "evidence_recall": ((ev or {}).get("retrieval") or {}).get("recall"),
            "unfixed_writer_differs": ((traj or {}).get("metadata") or {}).get("unfixed_writer_differs"),
            "saved_answer_chars": len(saved), "raw_final_chars": None if raw_final is None else len(raw_final),
            "forced_at_call": (q or {}).get("forced_at_call"),
            "forced_prompt_tokens": (q or {}).get("forced_prompt_tokens"),
        })
    n = len(ids)
    hist_seen = any("hist" in c for s_ in [primary, *extra] for c in s_.calls)
    count = lambda pred: sum(1 for r in rows if pred(r))  # noqa: E731
    reasons = {}
    for r in rows:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    summaries = [json.loads(p.read_text()) for p in [d / "summary.json"] if p.exists()]
    sm = summaries[0] if summaries else {}
    answered = count(lambda r: r["end_reason"] in ("final_answer", "forced_answer"))
    forced = [r for r in rows if r["forced_at_call"]]
    forced_ans = [r for r in rows if r["end_reason"] == "forced_answer"]
    own_ans = [r for r in rows if r["end_reason"] == "final_answer"]
    S = {
        "label": label, "dir": str(d), "merged": [str(m) for m in merges], "manifest": str(manifest),
        "model": sm.get("model"), "cap": primary.cap, "force_answer_tokens": sm.get("force_answer_tokens") or None,
        "context_handling": sm.get("context_handling"),
        "n_manifest": n, "accounted": count(lambda r: r["end_reason"] != "missing"),
        "pass_at_1": count(lambda r: r["correct"]) / n,
        "correct": count(lambda r: r["correct"]),
        "final_answer_rate": answered / n,  # any answer, including forced ones
        "accuracy_when_answered": count(lambda r: r["correct"]) / answered if answered else None,
        "answered_unforced": len(own_ans),
        "accuracy_unforced": sum(r["correct"] for r in own_ans) / len(own_ans) if own_ans else None,
        "forced": len(forced), "forced_answered": len(forced_ans),
        "accuracy_forced": sum(r["correct"] for r in forced_ans) / len(forced_ans) if forced_ans else None,
        "forced_at_call": dist([r["forced_at_call"] for r in forced]),
        "forced_prompt_tokens": dist([r["forced_prompt_tokens"] for r in forced]),
        "cap_hit_rate": reasons.get("call_cap", 0) / n,
        "reached_cap_rate": count(lambda r: r["reached_cap"]) / n,
        "end_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "judge": {k: count(lambda r, k=k: r["judge"] == k) for k in ("judged", "judge_failure", "not_judged")},
        "llm_calls_per_q": dist([r["n_llm_calls"] for r in rows]),
        "searches_per_q": dist([r["n_search"] for r in rows]),
        "doc_reads_per_q": dist([r["n_doc_reads"] for r in rows]),
        "completion_tokens_per_q": dist([r["completion_tokens"] for r in rows]),
        "prompt_tokens_per_q": dist([r["prompt_tokens"] for r in rows]),
        "max_prompt_tokens": dist([r["max_prompt_tokens"] for r in rows]),
        "evidence_recall": dist([r["evidence_recall"] for r in rows]),
        # history truncation is read off each outgoing request; runs before r7 did not record it
        "questions_with_history_truncation": count(lambda r: r["calls_truncated_history"] > 0) if hist_seen else None,
        "questions_losing_full_question": count(lambda r: r["calls_without_full_question"] > 0) if hist_seen else None,
        "unfixed_writer_would_differ": count(lambda r: r["unfixed_writer_differs"]),
        "answer_wall_s": sm.get("answer_wall_s"), "driver_wall_s": sm.get("driver_wall_s"),
        "concurrency": None, "issues": issues,
    }
    cfgs = sorted(d.glob("run_config*.json"))
    if cfgs:
        S["concurrency"] = json.loads(cfgs[0].read_text())["args"]["concurrency"]
    with open(d / "outcomes.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (d / "score.json").write_text(json.dumps(S, indent=2))
    return S


def table(out: Path, specs: list[str]) -> str:
    cols = []
    for s in specs:
        d, _, label = s.partition("=")
        cols.append((label or d, json.loads((Path(d) / "score.json").read_text())))
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    num = lambda x, f="{:.1f}": "–" if x is None else f.format(x)  # noqa: E731
    reasons = sorted({k for _, s in cols for k in s["end_reasons"]}, key=lambda k: -max(s["end_reasons"].get(k, 0) for _, s in cols))
    lines = ["| | " + " | ".join(l for l, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    row = lambda name, f: lines.append(f"| {name} | " + " | ".join(f(s) for _, s in cols) + " |")  # noqa: E731
    row("Model-call cap", lambda s: str(s["cap"]))
    row("Context handling", lambda s: s.get("context_handling") or (
        f"forced answer at {s['force_answer_tokens']:,} tokens, no trimming"
        if s.get("force_answer_tokens") else "Qwen-Agent trimming (58K)"))
    row("Questions in flight", lambda s: str(s["concurrency"]))
    row("**pass@1 (of 100)**", lambda s: f"**{pct(s['pass_at_1'])}**")
    row("Final-answer rate (incl. forced)", lambda s: pct(s["final_answer_rate"]))
    row("Accuracy when answered", lambda s: pct(s["accuracy_when_answered"]))
    row("Answered on its own: n, accuracy", lambda s: f"{s.get('answered_unforced', '–')}, {pct(s.get('accuracy_unforced'))}"
        if "answered_unforced" in s else "–")
    row("Forced to answer: n, answered, accuracy", lambda s: f"{s['forced']}, {s['forced_answered']}, {pct(s['accuracy_forced'])}"
        if s.get("forced") else "–")
    row("Call-cap hit rate", lambda s: pct(s["cap_hit_rate"]))
    for k in reasons:
        row(f"&nbsp;&nbsp;end: {k}", lambda s, k=k: str(s["end_reasons"].get(k, 0)))
    row("Model calls / question (mean, p50)", lambda s: f"{num(s['llm_calls_per_q']['mean'])}, {num(s['llm_calls_per_q']['p50'], '{:.0f}')}")
    row("Search calls / question (mean)", lambda s: num(s["searches_per_q"]["mean"]))
    row("Document reads (get_document / open) / question (mean)",
        lambda s: num((s.get("doc_reads_per_q") or {}).get("mean")))
    row("Generated tokens / question (mean)", lambda s: num(s["completion_tokens_per_q"]["mean"], "{:,.0f}"))
    row("Input tokens / question (mean)", lambda s: num(s["prompt_tokens_per_q"]["mean"], "{:,.0f}"))
    row("Largest prompt (p50, max)", lambda s: f"{num(s['max_prompt_tokens']['p50'], '{:,.0f}')}, {num(s['max_prompt_tokens']['max'], '{:,.0f}')}")
    nr = lambda x: "not recorded" if x is None else str(x)  # noqa: E731
    row("Questions with history truncation", lambda s: nr(s["questions_with_history_truncation"]))
    row("Questions whose prompt lost the full question", lambda s: nr(s["questions_losing_full_question"]))
    row("Evidence recall (mean)", lambda s: pct(s["evidence_recall"]["mean"] if s["evidence_recall"] else None))
    row("Judge: judged / failed / not judged", lambda s: f"{s['judge']['judged']} / {s['judge']['judge_failure']} / {s['judge']['not_judged']}")
    row("**Answering wall time (s)**", lambda s: f"**{num(s['answer_wall_s'], '{:,.0f}')}**")
    row("Consistency issues", lambda s: str(len(s["issues"])))
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("dir")
    r.add_argument("--manifest", required=True)
    r.add_argument("--merge", action="append", default=[])
    r.add_argument("--label", default="")
    t = sub.add_parser("table")
    t.add_argument("out")
    t.add_argument("specs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        S = score_run(Path(a.dir), Path(a.manifest), [Path(m) for m in a.merge], a.label or a.dir)
        brief = {k: S[k] for k in ("label", "accounted", "pass_at_1", "final_answer_rate", "cap_hit_rate", "end_reasons", "judge")}
        print(json.dumps(brief))
        for i in S["issues"]:
            print("ISSUE", i)
        sys.exit(0 if S["accounted"] == S["n_manifest"] and not S["issues"] else 1)
    print(table(Path(a.out), a.specs))


if __name__ == "__main__":
    main()
