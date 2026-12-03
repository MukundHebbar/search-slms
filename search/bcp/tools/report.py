#!/usr/bin/env python3
"""Build report.json and report.md for one run from ~/mas_slms/results/RUN_ID/<model tag>/.

Per model: startup phases (staging, retriever, vLLM), warm answering wall time and throughput,
latency and token distributions, judge accuracy and evidence recall, judge timing, vLLM scheduler
metrics (prefix-cache hit rate, preemptions, queueing, KV use) and GPU utilisation. Also derived
per-question costs (GPU-seconds, tokens) for extrapolating to other subset sizes or hardware.
Standard library only (runs on the login node or the laptop).
  report.py ~/mas_slms/results/bcp_u100_s42_20261130
"""
import csv
import json
import sys
from pathlib import Path


def load_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def timeline(p):
    ev = {}
    try:
        with open(p) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                ev.setdefault(row["event"], float(row["epoch"]))
    except Exception:
        pass
    return ev


def span(ev, a, b):
    return round(ev[b] - ev[a], 1) if a in ev and b in ev else None


def vllm_stats(path, t0, t1):
    """Scheduler metrics from the JSONL samples, restricted to the answering window [t0, t1]."""
    per_port = {}
    try:
        lines = Path(path).read_text().splitlines()
    except Exception:
        return None
    for line in lines:
        s = json.loads(line)
        if "m" not in s:
            continue
        if t0 and t1 and not (t0 - 30 <= s["t"] <= t1 + 30):
            continue
        per_port.setdefault(s["port"], []).append(s)

    def get(m, key):
        vals = [v for k, v in m.items() if k.split("{")[0] == key]
        return sum(vals) if vals else None

    out = {}
    for port, ss in per_port.items():
        first, last = ss[0]["m"], ss[-1]["m"]

        def delta(key):
            a, b = get(first, key), get(last, key)
            return None if a is None or b is None else b - a

        hits, queries = delta("vllm:prefix_cache_hits_total"), delta("vllm:prefix_cache_queries_total")
        running = [get(x["m"], "vllm:num_requests_running") for x in ss]
        waiting = [get(x["m"], "vllm:num_requests_waiting") for x in ss]
        kv = [get(x["m"], "vllm:kv_cache_usage_perc") or get(x["m"], "vllm:gpu_cache_usage_perc") for x in ss]
        running, waiting, kv = ([v for v in xs if v is not None] for xs in (running, waiting, kv))
        out[str(port)] = {
            "samples": len(ss),
            "prefix_cache_hit_rate": round(hits / queries, 4) if hits is not None and queries else None,
            "preemptions": delta("vllm:num_preemptions_total"),
            "prompt_tokens": delta("vllm:prompt_tokens_total"),
            "generation_tokens": delta("vllm:generation_tokens_total"),
            "running_mean": round(sum(running) / len(running), 1) if running else None,
            "running_max": max(running) if running else None,
            "waiting_mean": round(sum(waiting) / len(waiting), 1) if waiting else None,
            "waiting_max": max(waiting) if waiting else None,
            "kv_usage_mean": round(sum(kv) / len(kv), 3) if kv else None,
            "kv_usage_max": max(kv) if kv else None,
        }
    return out


def gpu_stats(path, t0, t1):
    from datetime import datetime
    rows = {}
    try:
        with open(path) as f:
            for r in csv.reader(f):
                if not r or r[0].startswith("timestamp"):
                    continue
                try:
                    t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                except ValueError:
                    continue
                if t0 and t1 and not (t0 <= t <= t1):
                    continue
                idx = r[1].strip()
                num = lambda s: float(s.strip().split()[0]) if s.strip().split()[0][0].isdigit() else None  # noqa: E731
                rows.setdefault(idx, []).append((num(r[2]), num(r[4]), num(r[6])))
    except Exception:
        return None

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 1) if xs else None

    return {i: {"util_pct_mean": mean([x[0] for x in v]), "mem_used_mib_mean": mean([x[1] for x in v]),
                "power_w_mean": mean([x[2] for x in v]), "samples": len(v)} for i, v in rows.items()}


def model_report(d: Path) -> dict:
    ev, evj = timeline(d / "timeline.tsv"), timeline(d / "timeline_judge.tsv")
    s = load_json(d / "summary.json") or {}
    cfg = load_json(d / "run_config.json") or load_json(d / "run_config.s0.json") or {}
    jt = load_json(d / "judge_timing.json") or {}
    es = load_json(d / "eval" / "evaluation_summary.json") or {}
    info = d / "metrics" / "node_info.txt"  # nvidia-smi rows "index, name, driver, memory" of the allocated GPUs
    n_gpus = sum(1 for ln in info.read_text().splitlines() if ln[:1].isdigit() and "," in ln) \
        if info.exists() else None
    vllm_ports = sorted(k[len("vllm_"):-len("_ready")] for k in ev if k.startswith("vllm_") and k.endswith("_ready"))
    ret_ports = sorted(k[len("retriever_"):-len("_ready")] for k in ev
                       if k.startswith("retriever_") and k.endswith("_ready"))
    checks = [c for c in (load_json(p) for p in sorted(d.glob("retrieval_check*.json"))) if c]
    t0, t1 = ev.get("driver_start"), ev.get("driver_end")
    wall = s.get("answer_wall_s")
    n = s.get("finished") or 0
    judge_n = jt.get("judgments")
    rep = {
        "model": s.get("model") or cfg.get("args", {}).get("model"),
        "host": cfg.get("host"),
        "gpus_used_answering": n_gpus,
        "concurrency": cfg.get("args", {}).get("concurrency"),
        "driver_processes": (cfg.get("shard") or {}).get("of", 1),
        "startup_s": {
            "staging": span(ev, "stage_start", "stage_end"),
            **{f"retriever_{p}": span(ev, f"retriever_{p}_launch", f"retriever_{p}_ready") for p in ret_ports},
            **{f"vllm_{p}": span(ev, f"vllm_{p}_launch", f"vllm_{p}_ready") for p in vllm_ports},
            "job_start_to_services_ready": span(ev, "job_start", "services_ready"),
            "retrieval_check": span(ev, "retrieval_check_start", "retrieval_check_end"),
        },
        "retrievers": len(ret_ports),
        "retrieval_check": {"queries": sum(c["queries"] for c in checks),
                            "exact_order_match": sum(c["exact_order_match"] for c in checks),
                            "same_set_match": sum(c["same_set_match"] for c in checks),
                            "per_server": [{k: v for k, v in c.items() if k != "mismatches"} for c in checks]},
        "answering": {
            "driver_wall_s": span(ev, "driver_start", "driver_end"),
            "answer_wall_s": wall,
            "questions": n, "planned": s.get("planned"),
            "questions_per_min": s.get("questions_per_min"),
            "status_counts": s.get("status_counts"),
            "completion_rate": s.get("completion_rate"),
            "infra_retries": s.get("infra_retries"),
            "question_latency_s": s.get("question_latency_s"),
            "llm_calls_per_question": s.get("llm_calls_per_question"),
            "searches_per_question": s.get("searches_per_question"),
            "questions_hitting_call_limit": s.get("questions_hitting_call_limit"),
            "tokens": s.get("totals"),
            "prompt_tokens_per_question": s.get("prompt_tokens_per_question"),
            "completion_tokens_per_question": s.get("completion_tokens_per_question"),
            "max_prompt_tokens_per_question": s.get("max_prompt_tokens_per_question"),
            "call_latency_s": s.get("call_latency_s"), "call_ttft_s": s.get("call_ttft_s"),
            "call_decode_tok_per_s": s.get("call_decode_tok_per_s"),
            "call_finish_reasons": s.get("call_finish_reasons"),
            "search_latency_s": s.get("tool_latency_s"), "tool_errors": s.get("tool_errors"),
        },
        "shutdown_s": span(ev, "shutdown_start", "shutdown_end"),
        "judge": {
            "accuracy_pct": es.get("Accuracy (%)"), "evidence_recall_pct": es.get("Recall (%)"),
            "calibration_error_pct": es.get("Calibration Error (%)"), "avg_tool_stats": es.get("avg_tool_stats"),
            "staging_s": span(evj, "stage_start", "stage_end"),
            "engine_init_s": jt.get("engine_init_s"), "grading_s": jt.get("grading_s"),
            "judgments": judge_n, "judgments_per_s": jt.get("judgments_per_s"),
            "judge_script_total_s": jt.get("total_s"), "judge_job_s": span(evj, "judge_job_start", "judge_job_end"),
            "batches": jt.get("batches"),
        },
        "vllm": vllm_stats(d / "metrics" / "vllm_metrics.jsonl", t0, t1),
        "gpu_answering": gpu_stats(d / "metrics" / "gpu.csv", t0, t1),
        "per_question_costs": {
            "answer_gpu_s": round(n_gpus * wall / n, 1) if n_gpus and wall and n else None,
            "answer_wall_s_at_this_concurrency": round(wall / n, 1) if wall and n else None,
            "prompt_tokens": round(s["totals"]["prompt_tokens"] / n) if n and s.get("totals") else None,
            "completion_tokens": round(s["totals"]["completion_tokens"] / n) if n and s.get("totals") else None,
            "judge_gpu_s": round(4 * jt["grading_s"] / judge_n, 2) if judge_n and jt.get("grading_s") else None,
        },
    }
    return rep


def fmt(x, nd=1):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def markdown(run_id, reps):
    L = [f"# BrowseComp-Plus run `{run_id}`", ""]
    cols = list(reps)
    L += ["| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]

    def row(label, f):
        vals = []
        for c in cols:
            try:
                vals.append(fmt(f(reps[c])))
            except Exception:
                vals.append("–")
        L.append(f"| {label} | " + " | ".join(vals) + " |")

    row("Accuracy (pass@1, %)", lambda r: r["judge"]["accuracy_pct"])
    row("Evidence recall (%)", lambda r: r["judge"]["evidence_recall_pct"])
    row("Gave a final answer / judged correct",
        lambda r: f'{r["answering"]["status_counts"].get("completed", 0)} / '
                  f'{round(r["judge"]["accuracy_pct"] * r["answering"]["planned"] / 100)}')
    row("Completion rate", lambda r: f'{r["answering"]["completion_rate"]:.2f}')
    row("Questions finished / planned", lambda r: f'{r["answering"]["questions"]}/{r["answering"]["planned"]}')
    row("GPUs (answering) / concurrency", lambda r: f'{r["gpus_used_answering"]} / {r["concurrency"]}')
    row("Retriever processes / vLLM servers / driver processes",
        lambda r: f'{r["retrievers"]} / {sum(1 for k in r["startup_s"] if k.startswith("vllm_"))} / '
                  f'{r["driver_processes"]}')
    row("Retriever check vs stock server (exact docid order)",
        lambda r: f'{r["retrieval_check"]["exact_order_match"]}/{r["retrieval_check"]["queries"]}')
    row("Startup: job start to services ready (s)", lambda r: r["startup_s"]["job_start_to_services_ready"])
    row("Startup: slowest retriever (s)",
        lambda r: max(v for k, v in r["startup_s"].items() if k.startswith("retriever_") and v is not None))
    row("Startup: slowest vLLM server (s)",
        lambda r: max(v for k, v in r["startup_s"].items() if k.startswith("vllm_") and v is not None))
    row("**Answering wall time (s)**", lambda r: r["answering"]["answer_wall_s"])
    row("Questions per minute", lambda r: r["answering"]["questions_per_min"])
    row("Question latency p50 / p95 (s)", lambda r: f'{fmt(r["answering"]["question_latency_s"]["p50"], 0)} / '
        f'{fmt(r["answering"]["question_latency_s"]["p95"], 0)}')
    row("LLM calls per question (mean)", lambda r: r["answering"]["llm_calls_per_question"]["mean"])
    row("Searches per question (mean)", lambda r: r["answering"]["searches_per_question"]["mean"])
    row("Questions hitting the 20-call limit", lambda r: r["answering"]["questions_hitting_call_limit"])
    row("Input tokens per question (mean)", lambda r: r["answering"]["prompt_tokens_per_question"]["mean"])
    row("Generated tokens per question (mean)", lambda r: r["answering"]["completion_tokens_per_question"]["mean"])
    row("Calls cut at 10,000 tokens", lambda r: r["answering"]["call_finish_reasons"].get("length", 0))
    row("Decode tok/s per call (p50)", lambda r: r["answering"]["call_decode_tok_per_s"]["p50"])
    row("Search latency p50 / p95 (s)", lambda r: f'{fmt(r["answering"]["search_latency_s"]["p50"], 3)} / '
        f'{fmt(r["answering"]["search_latency_s"]["p95"], 3)}')
    row("Prefix-cache hit rate (mean over servers)",
        lambda r: f'{sum(v["prefix_cache_hit_rate"] for v in r["vllm"].values()) / len(r["vllm"]):.2f}')
    row("Cached share of input tokens (client side)",
        lambda r: f'{r["answering"]["tokens"]["cached_prompt_tokens"] / r["answering"]["tokens"]["prompt_tokens"]:.2f}')
    row("Preemptions (sum over servers)", lambda r: sum(v["preemptions"] or 0 for v in r["vllm"].values()))
    row("Infra retries / tool errors", lambda r: f'{r["answering"]["infra_retries"]} / {r["answering"]["tool_errors"]}')
    row("Judge engine startup (s)", lambda r: r["judge"]["engine_init_s"])
    row("Judge grading time (s)", lambda r: r["judge"]["grading_s"])
    row("Judgments per second", lambda r: r["judge"]["judgments_per_s"])
    row("GPU-seconds per question (answering)", lambda r: r["per_question_costs"]["answer_gpu_s"])
    L += ["", "Full details: `report.json`. Raw data: per-model `calls*.jsonl`, `tools*.jsonl`, `questions*.jsonl`, "
          "`timeline*.tsv`, `metrics/`, `eval/`."]
    return "\n".join(L) + "\n"


def notes(root: Path) -> str:
    p = root / "NOTES.md"  # hand-written run notes (incidents, retries), appended verbatim
    return "\n" + p.read_text() if p.exists() else ""


def main():
    root = Path(sys.argv[1]).expanduser()
    reps = {d.name: model_report(d) for d in sorted(root.iterdir()) if d.is_dir() and (d / "timeline.tsv").exists()}
    (root / "report.json").write_text(json.dumps(reps, indent=2))
    md = markdown(root.name, reps) + notes(root)
    (root / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
