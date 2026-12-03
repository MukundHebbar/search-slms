#!/usr/bin/env python
"""Convert i-DeepSearch's output (AGENT_DIR/node_*_shard_*.jsonl, one record per question) into this project's
run layout, so the official judge (runner/judge.sh) and tools/score.py treat it like any other condition:

  trajectories/run_<qid>.json  BrowseComp-Plus record: status, retrieved_docids, result (reasoning, every tool
                               call with its full output, and the final answer text, which the judge grades)
  questions.jsonl   one line per question: end reason, rounds, tool calls, tokens, masking, question intact
  calls.jsonl       one line per model call (their turn_stats): prompt and output tokens, latency
  tools.jsonl       one line per tool call
  run_config.json, summary.json

Each record carries two message lists: full_messages (everything, unmasked) and final_messages (the working
context as last sent: older browser results replaced by their archive placeholder, results over 12,000
characters cut). The trajectory shows full_messages. For the masking record, their own masking function
(tools/context_management._auto_archive_old_results, imported from the pinned checkout) is replayed over
full_messages round by round; the replay must reproduce final_messages' archived set, and it gives per call
how many results were masked and whether the question was sent intact.

End reasons, following their loop (deploy_agent.run_one): final_answer when the last reply has no tool call
and passes their answer check; call_cap when the 500 rounds ran out; agent_error when all 5 attempts failed.
A reply cut off at max_tokens does not end their loop (the next round continues), so it is counted per call.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

MAX_TOOL_RESULT_CHARS = 12000      # deploy_agent.run_one: working-context cut of a tool result
MAX_TOKENS_PER_CALL = 8192         # utils/openai_generator.generate: max_tokens default


def answered(content: str) -> bool:
    """Their termination check on a reply without tool calls (deploy_agent.run_one)."""
    c = (content or "").lower()
    return (("<answer>" in c and "</answer>" in c) or ("exact answer:" in c and "confidence:" in c)
            or "final answer:" in c or "answer:" in c)


def load_records(agent_dir: Path) -> dict:
    recs = {}
    for p in sorted(glob.glob(str(agent_dir / "node_*_shard_*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                recs[str(r["qid"])] = r   # a rerun's record (appended later) wins
    return recs


def url_to_docid(corpus_glob: str) -> dict:
    import duckdb
    rows = duckdb.sql(f"SELECT docid, url FROM read_parquet('{corpus_glob}')").fetchall()
    m = {}
    for docid, url in rows:
        m.setdefault(url, str(docid))
    return m


def replay_masking(full: list, k: int, archive, is_archived) -> tuple[list, list]:
    """Rebuild the working context before each model call exactly as run_one does: archive old browser
    results (their function), then send. Returns per-call (masked results, question intact) and the working
    context after the last round (what final_messages holds)."""
    work = [dict(full[0]), dict(full[1])]
    errors: set = set()
    per_call, rnd, i = [], 0, 2
    while i < len(full):
        m = full[i]
        if m["role"] == "assistant":
            rnd += 1
            archive(work, rnd, k, errors)
            per_call.append({"masked_results": sum(1 for w in work if w["role"] == "tool" and is_archived(str(w.get("content", "")))),
                             "question_intact": work[1].get("content") == full[1].get("content")})
            work.append(dict(m))
        elif m["role"] == "tool":
            content = str(m.get("content", ""))
            if content.startswith(("Error executing ", "Error rendering ")):   # run_one's is_error test
                errors.add(m.get("tool_call_id", ""))
            else:
                errors.discard(m.get("tool_call_id", ""))
                if len(content) > MAX_TOOL_RESULT_CHARS:
                    content = content[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
            work.append({**m, "content": content})
        i += 1
    return per_call, work


def convert(rec: dict, k: int, max_rounds: int, url2doc: dict, masking) -> tuple[dict, dict, list, list]:
    qid = str(rec["qid"])
    full, final = rec.get("full_messages") or [], rec.get("final_messages") or []
    stats = rec.get("turn_stats") or []
    calls_by_id, result, counts = {}, [], Counter()
    tools = []
    outputs = {m.get("tool_call_id"): str(m.get("content", "")) for m in full if m.get("role") == "tool"}
    for m in full[2:]:
        if m.get("role") != "assistant":
            continue
        if (m.get("reasoning_content") or "").strip():
            result.append({"type": "reasoning", "tool_name": None, "arguments": None, "output": [m["reasoning_content"].strip()]})
        for tc in m.get("tool_calls") or []:
            name = tc["function"]["name"]
            short = name.split(".", 1)[-1]
            out = outputs.get(tc.get("id"))
            counts[short] += 1
            err = out is None or out.startswith(("Error executing ", "Error rendering "))
            result.append({"type": "tool_call", "tool_name": short, "arguments": tc["function"].get("arguments"), "output": out})
            tools.append({"qid": qid, "attempt": rec.get("attempts"), "tool": name, "args": tc["function"].get("arguments"),
                          "error": out if err else None, "out_chars": len(out or "")})
        if not m.get("tool_calls") and (m.get("content") or "").strip():
            result.append({"type": "output_text", "tool_name": None, "arguments": None, "output": m["content"].strip()})
    last = full[-1] if full else {}
    ok_answer = (rec.get("status") == "success" and last.get("role") == "assistant" and not last.get("tool_calls")
                 and answered(last.get("content")))
    if rec.get("status") != "success":
        end = "agent_error"
    elif ok_answer:
        end = "final_answer"
    elif len(stats) >= max_rounds:
        end = "call_cap"
    else:
        end = "no_answer"
    docids, seen = [], set()
    for u in rec.get("retrieved_urls") or []:
        d = url2doc.get(u)
        if d and d not in seen:
            seen.add(d)
            docids.append(d)
    traj = {"query_id": qid, "tool_call_counts": dict(counts), "status": "completed" if ok_answer else "incomplete",
            "retrieved_docids": docids, "result": result,
            "metadata": {"agent": "i-DeepSearch observation-masking", "attempts": rec.get("attempts"),
                         "retrieved_urls": len(rec.get("retrieved_urls") or []), "urls_not_in_corpus":
                         sum(1 for u in rec.get("retrieved_urls") or [] if u not in url2doc)}}
    per_call, replayed = masking(full, k) if (masking and full) else ([], None)
    match = None
    if replayed is not None:
        arch = lambda msgs: [masking.is_archived(str(m.get("content", ""))) for m in msgs if m.get("role") == "tool"]  # noqa: E731
        match = arch(replayed) == arch(final) and len(replayed) == len(final)
    calls = []
    for j, t in enumerate(stats):
        pc = per_call[j] if j < len(per_call) else {}
        calls.append({"qid": qid, "attempt": rec.get("attempts"), "call": t["round"],
                      "usage": {"prompt_tokens": t.get("input_tokens"), "completion_tokens": t.get("output_tokens")},
                      "latency_s": t.get("latency_s"),
                      "finish_reason": "length" if (t.get("output_tokens") or 0) >= MAX_TOKENS_PER_CALL else "stop",
                      "hist": {"truncated": False, "question_intact": pc.get("question_intact", True),
                               "masked_results": pc.get("masked_results")}})
    q = {"qid": qid, "attempt": rec.get("attempts"), "status": "completed" if ok_answer else
         ("agent_error" if end == "agent_error" else "incomplete"), "end_reason": end,
         "error": rec.get("error"), "latency_s": rec.get("latency_s"),
         "n_llm_calls": len(stats), "n_tool_calls": sum(counts.values()), "n_search": counts.get("search", 0),
         "n_open": counts.get("open", 0), "n_find": counts.get("find", 0),
         "n_tool_errors": sum(1 for t in tools if t["error"]),
         "prompt_tokens": sum(t.get("input_tokens") or 0 for t in stats),
         "completion_tokens": sum(t.get("output_tokens") or 0 for t in stats),
         "max_prompt_tokens": max((t.get("input_tokens") or 0 for t in stats), default=0),
         "calls_hit_max_tokens": sum(1 for c in calls if c["finish_reason"] == "length"),
         "masked_results_final": sum(1 for m in final if m.get("role") == "tool"
                                     and masking and masking.is_archived(str(m.get("content", "")))),
         "max_masked_results": max((c["hist"]["masked_results"] or 0 for c in calls), default=0),
         "calls_without_full_question": sum(1 for c in calls if not c["hist"]["question_intact"]),
         "masking_replay_matches": match, "n_retrieved_docids": len(docids)}
    return traj, q, calls, tools


class Masking:
    """Their masking function, from the pinned checkout, with the helpers the replay needs."""
    def __init__(self, repo: str):
        sys.path.insert(0, repo)
        from tools import context_management as cm
        self.archive, self.is_archived = cm._auto_archive_old_results, cm._is_archived

    def __call__(self, full, k):
        return replay_masking(full, k, self.archive, self.is_archived)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True, help="glob of the corpus parquet files (docid, url)")
    ap.add_argument("--ids-repo", default=os.environ.get("IDS_REPO"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--mask-turns", type=int, required=True)
    ap.add_argument("--max-rounds", type=int, default=500)
    ap.add_argument("--t0", type=float, help="agent start (epoch s)")
    ap.add_argument("--t1", type=float, help="agent end (epoch s)")
    ap.add_argument("--config", default="{}", help="JSON with the run's settings, recorded in run_config.json")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "trajectories").mkdir(parents=True, exist_ok=True)
    recs = load_records(Path(a.agent_dir))
    url2doc = url_to_docid(a.corpus)
    masking = Masking(a.ids_repo) if a.ids_repo else None
    qs = []
    with open(out / "questions.jsonl", "w") as fq, open(out / "calls.jsonl", "w") as fc, open(out / "tools.jsonl", "w") as ft:
        for qid, rec in recs.items():
            traj, q, calls, tools = convert(rec, a.mask_turns, a.max_rounds, url2doc, masking)
            (out / "trajectories" / f"run_{qid}.json").write_text(json.dumps(traj, indent=2, ensure_ascii=False))
            fq.write(json.dumps(q) + "\n")
            fc.writelines(json.dumps(c) + "\n" for c in calls)
            ft.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in tools)
            qs.append(q)
    cfg = json.loads(a.config)
    cfg.update({"agent": "i-DeepSearch observation-masking", "max_llm_calls": a.max_rounds,
                "force_archive_after_turns": a.mask_turns, "max_tokens_per_call": MAX_TOKENS_PER_CALL,
                "tool_result_chars_in_context": MAX_TOOL_RESULT_CHARS})
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    ends = Counter(q["end_reason"] for q in qs)
    summary = {"model": a.model, "questions": len(qs), "end_reasons": dict(ends),
               "context_handling": f"observation masking: last {a.mask_turns} search turns kept",
               "answer_wall_s": (a.t1 - a.t0) if a.t0 and a.t1 else None, "driver_wall_s": (a.t1 - a.t0) if a.t0 and a.t1 else None,
               "llm_calls": sum(q["n_llm_calls"] for q in qs), "tool_calls": sum(q["n_tool_calls"] for q in qs),
               "prompt_tokens": sum(q["prompt_tokens"] for q in qs), "completion_tokens": sum(q["completion_tokens"] for q in qs),
               "calls_hit_max_tokens": sum(q["calls_hit_max_tokens"] for q in qs),
               "questions_without_full_question": sum(1 for q in qs if q["calls_without_full_question"]),
               "masking_replay_mismatches": [q["qid"] for q in qs if q["masking_replay_matches"] is False]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("questions", "end_reasons", "answer_wall_s", "calls_hit_max_tokens",
                                                  "questions_without_full_question", "masking_replay_mismatches")}))


if __name__ == "__main__":
    main()
