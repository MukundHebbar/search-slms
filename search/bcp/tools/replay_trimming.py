#!/usr/bin/env python
"""Replay Qwen-Agent's input trimming offline, call by call, on saved trajectories (CPU only).

For every model call of every question in a condition directory (cN/), rebuild the history Qwen-Agent held
before that call (the question plus the saved response messages up to that point), add the default system
message as Qwen-Agent's chat() does, and run its own qwen_agent.llm.base._truncate_input_messages_roughly
with the 58,000-token budget. Records what was sent of the first user message (question, answer-format
instructions), how many tool results were cut and how far, and the counted tokens; and checks that against
the runner's live record of the same call (calls*.jsonl `hist`). Relates trimming to calls that ran out of
output tokens (finish_reason=length).

  replay_trimming.py COND_DIR QUERIES_TSV      -> COND_DIR/trimming_replay.jsonl, trimming_summary.json
"""
import csv
import gzip
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["BCP_REPO"]) / "search_agent"))
import qwen_client  # noqa: E402  upstream build_messages (the exact first user message)
from qwen_agent.llm import base as qa_base  # noqa: E402
from qwen_agent.llm.schema import DEFAULT_SYSTEM_MESSAGE, FUNCTION, SYSTEM, USER, Message  # noqa: E402
from qwen_agent.settings import DEFAULT_MAX_INPUT_TOKENS  # noqa: E402
from qwen_agent.utils.utils import extract_text_from_message  # noqa: E402


def text(m):
    return extract_text_from_message(m, add_upload_info=True)


def main():
    d, qtsv = Path(sys.argv[1]), Path(sys.argv[2])
    questions = {r[0].strip(): r[1].strip() for r in csv.reader(open(qtsv, encoding="utf-8"), delimiter="\t")}
    calls = {}
    for p in sorted(d.glob("calls*.jsonl")):
        for line in open(p, encoding="utf-8"):
            c = json.loads(line)
            calls[(c["qid"], c["attempt"], c["call"])] = c
    out = open(d / "trimming_replay.jsonl", "w", encoding="utf-8")
    rows = []
    for rp in sorted((d / "raw").glob("run_*.json.gz")):
        with gzip.open(rp, "rt", encoding="utf-8") as f:
            raw = json.load(f)
        qid, att = raw["qid"], raw["attempt"]
        prompt = qwen_client.build_messages(query=questions[qid], system_prompt=None,
                                            query_template="QUERY_TEMPLATE_NO_GET_DOCUMENT")[-1]["content"]
        q_part, _, fmt_part = prompt.partition("Your response should be in the following format:")
        resp = [Message(**m) for m in raw["response"]]
        # call boundaries: a call's output is a run of assistant messages, followed by its tool results
        starts = [i for i, m in enumerate(resp) if m.role != FUNCTION and (i == 0 or resp[i - 1].role == FUNCTION)]
        for k, s in enumerate(starts, start=1):
            hist = [Message(role=USER, content=prompt)] + resp[:s]
            if DEFAULT_SYSTEM_MESSAGE:
                hist = [Message(role=SYSTEM, content=DEFAULT_SYSTEM_MESSAGE)] + hist
            sent = qa_base._truncate_input_messages_roughly(hist, DEFAULT_MAX_INPUT_TOKENS)
            users = [m for m in sent if m.role == USER]
            u = text(users[0]) if users else ""
            fn_in = [text(m) for m in hist if m.role == FUNCTION]
            fn_out = [text(m) for m in sent if m.role == FUNCTION]
            cut = [(len(b), len(a)) for a, b in zip(reversed(fn_out), reversed(fn_in)) if len(a) < len(b)]
            live = (calls.get((qid, att, k)) or {})
            lh = live.get("hist") or {}
            row = {
                "qid": qid, "attempt": att, "call": k,
                "counted_tokens_in": sum(qa_base.tokenizer.count_tokens(text(m)) for m in hist),
                "user_chars_sent": len(u), "user_chars_full": len(prompt),
                "question_intact": q_part.strip() in u, "format_intact": fmt_part.strip() in u,
                "user_dropped": not users,
                "tool_results": len(fn_in), "tool_results_sent": len(fn_out), "tool_results_cut": len(cut),
                "cut_to_chars_p50": statistics.median(a for _, a in cut) if cut else None,
                "reasoning_chars_sent": sum(len(m.reasoning_content or "") for m in sent),
                "live_question_intact": lh.get("question_intact"), "live_tool_results_cut": lh.get("tool_responses_cut"),
                "finish_reason": live.get("finish_reason"),
                "prompt_tokens": (live.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (live.get("usage") or {}).get("completion_tokens"),
            }
            row["agrees_with_live"] = (lh == {} or (lh.get("question_intact") == (u == prompt or prompt in u)
                                                    and lh.get("tool_responses_cut") == len(cut)))
            row["trimmed"] = bool(row["tool_results_cut"] or not row["question_intact"] or not row["format_intact"])
            rows.append(row)
            out.write(json.dumps(row) + "\n")
    trimmed = [r for r in rows if r["trimmed"]]

    def rate(rs, pred):
        return round(sum(1 for r in rs if pred(r)) / len(rs), 3) if rs else None

    S = {
        "dir": str(d), "budget_tokens": DEFAULT_MAX_INPUT_TOKENS, "calls": len(rows),
        "calls_trimmed": len(trimmed),
        "first_trimmed_call_p50": statistics.median(min(r["call"] for r in trimmed if r["qid"] == q)
                                                     for q in {r["qid"] for r in trimmed}) if trimmed else None,
        "calls_question_cut": sum(1 for r in rows if not r["question_intact"]),
        "calls_question_gone": sum(1 for r in rows if r["user_dropped"] or r["user_chars_sent"] == 0),
        "calls_format_cut": sum(1 for r in rows if not r["format_intact"]),
        "questions_with_question_cut": len({r["qid"] for r in rows if not r["question_intact"]}),
        "live_record_agreement": rate(rows, lambda r: r["agrees_with_live"]),
        "length_rate_untrimmed": rate([r for r in rows if not r["trimmed"]], lambda r: r["finish_reason"] == "length"),
        "length_rate_trimmed_question_intact": rate([r for r in trimmed if r["question_intact"]], lambda r: r["finish_reason"] == "length"),
        "length_rate_question_cut": rate([r for r in rows if not r["question_intact"]], lambda r: r["finish_reason"] == "length"),
    }
    (d / "trimming_summary.json").write_text(json.dumps(S, indent=2))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
