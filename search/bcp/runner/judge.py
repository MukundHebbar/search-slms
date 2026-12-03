#!/usr/bin/env python
"""Run the official judge (scripts_evaluation/evaluate_run.py, unmodified) over one or more trajectory
directories, with timing and judgment reconciliation.

  judge.py --timing-out T.json --input-dirs A/trajectories,B/trajectories [--retries 2] [--mock-judge P.jsonl] \
      -- --eval_dir ... --ground_truth ... --model ... --tensor_parallel_size 4 --batch_size 64
Everything after `--` goes to evaluate_run.py for every input directory.

  * One vLLM engine serves all directories and retries: vLLM's LLM is wrapped so the engine is built once,
    and engine startup and each judge batch are timed separately, with token counts per batch.
  * Reconciliation: evaluate_run.py skips trajectories that already have an eval file, and drops a whole
    batch on an engine exception (no eval files), so judgments can go missing silently. After each pass,
    every completed, non-empty answer must have an eval file with a parsed yes/no verdict; failed eval
    files are deleted and the evaluator rerun on that directory, up to --retries times. Anything still
    failing is listed in judge_reconcile.json (and counted wrong out of the full manifest by score.py).
  * --mock-judge: a fake engine for the CPU-only preflight that records every judge prompt (no model).
"""
import json
import os
import sys
import time
import types
from pathlib import Path


def judge_failures(traj_dir: Path, eval_dir: Path) -> list[str]:
    bad = []
    for tp in sorted(traj_dir.glob("*.json")):
        t = json.loads(tp.read_text(encoding="utf-8"))
        res = t.get("result") or []
        answer = res[-1]["output"] if res and res[-1].get("type") == "output_text" else ""
        if t.get("status") != "completed" or not str(answer).strip():
            continue  # the evaluator counts these wrong without judging
        ep = eval_dir / f"{tp.stem}_eval.json"
        if not ep.exists():
            bad.append(tp.stem)
            continue
        e = json.loads(ep.read_text(encoding="utf-8"))
        jr = e.get("judge_result") or {}
        if not e.get("judge_response") or jr.get("parse_error") or jr.get("correct") is None:
            bad.append(tp.stem)
    return bad


def mock_engine(prompts_out: Path):
    """Fake vLLM LLM: says correct iff the response holds ANSWER-<qid>. BCP_MOCK_JUDGE_FAULTS injects faults:
    `garbage=<qid>` answers that qid's first judgment with unparsable text; `raise_first_batch` fails batch 1."""
    faults = set(filter(None, os.environ.get("BCP_MOCK_JUDGE_FAULTS", "").split(",")))
    state = {"batches": 0, "garbaged": set()}

    class Out:
        def __init__(self, text):
            self.text, self.token_ids, self.finish_reason = text, [0] * max(1, len(text) // 4), "stop"

    class Res:
        def __init__(self, prompt, text):
            self.prompt_token_ids, self.outputs = [0] * (len(prompt) // 4), [Out(text)]

    class LLM:
        def __init__(self, *a, **k):
            pass

        def chat(self, messages_list, sampling_params, **kw):
            state["batches"] += 1
            if "raise_first_batch" in faults and state["batches"] == 1:
                raise RuntimeError("mock judge: injected batch failure")
            outs = []
            with prompts_out.open("a", encoding="utf-8") as f:
                for msgs in messages_list:
                    p = msgs[-1]["content"]
                    f.write(json.dumps({"prompt": p}) + "\n")
                    import re
                    m = re.search(r"ANSWER-(\d+)", p)
                    qid = m.group(1) if m else None
                    if qid and f"garbage={qid}" in faults and qid not in state["garbaged"]:
                        state["garbaged"].add(qid)
                        outs.append(Res(p, "???"))
                        continue
                    ok = "yes" if qid and f"Exact Answer: ANSWER-{qid}" in p else "no"
                    outs.append(Res(p, f"extracted_final_answer: ANSWER-{qid}\n\nreasoning: mock\n\n"
                                       f"correct: {ok}\n\nconfidence: 77%"))
            return outs

    return LLM


def main() -> None:
    sep = sys.argv.index("--")
    own, rest = sys.argv[1:sep], sys.argv[sep + 1:]
    opt = {own[i]: own[i + 1] for i in range(0, len(own), 2)}
    timing_out = Path(opt["--timing-out"])
    input_dirs = [Path(d) for d in opt["--input-dirs"].split(",") if d]
    retries = int(opt.get("--retries", 2))
    mock = opt.get("--mock-judge")
    if mock:  # the evaluator imports vLLM at module level; the preflight runs on CPU without it
        stub = types.ModuleType("vllm")
        stub.LLM = None
        stub.SamplingParams = lambda **k: types.SimpleNamespace(**k)
        sys.modules["vllm"] = stub
    sys.path.insert(0, str(Path(os.environ["BCP_REPO"]) / "scripts_evaluation"))
    import evaluate_run as ev  # noqa: E402  upstream judge, unmodified

    T = {"argv": rest, "input_dirs": [str(d) for d in input_dirs], "batches": [], "reconcile": {}}
    real_llm = mock_engine(Path(mock)) if mock else ev.LLM
    engine = {}

    def shared_llm(*a, **k):  # build once, reuse for every directory and retry
        if "llm" in engine:
            return engine["llm"]
        t0 = time.time()
        llm = real_llm(*a, **k)
        T["engine_init_s"] = time.time() - t0
        orig_chat = llm.chat

        def chat(messages, sampling_params, **kw):
            t = time.time()
            outs = orig_chat(messages, sampling_params, **kw)
            T["batches"].append({
                "n": len(messages), "seconds": time.time() - t,
                "prompt_tokens": sum(len(o.prompt_token_ids or []) for o in outs),
                "output_tokens": sum(len(o.outputs[0].token_ids) for o in outs if o.outputs),
                "hit_max_tokens": sum(1 for o in outs if o.outputs and o.outputs[0].finish_reason == "length"),
            })
            return outs

        llm.chat = chat
        engine["llm"] = llm
        return llm

    ev.LLM = shared_llm
    eval_root = Path(rest[rest.index("--eval_dir") + 1])
    T["t_start"] = time.time()
    rc = 0
    try:
        for d in input_dirs:
            out_dir = ev.mirror_directory_structure(d, eval_root)
            rounds = []
            for r in range(retries + 1):
                sys.argv = ["evaluate_run.py", "--input_dir", str(d), *rest]
                ev.main()
                bad = judge_failures(d, out_dir)
                rounds.append(bad)
                if not bad:
                    break
                print(f"[judge] {d}: {len(bad)} completed answers without a parsed judgment: {bad}; "
                      f"{'retrying' if r < retries else 'giving up'}", flush=True)
                if r < retries:
                    for stem in bad:
                        (out_dir / f"{stem}_eval.json").unlink(missing_ok=True)
            T["reconcile"][str(d)] = {"eval_dir": str(out_dir), "failures_by_round": rounds, "final_failures": rounds[-1]}
            (out_dir / "judge_reconcile.json").write_text(json.dumps(T["reconcile"][str(d)], indent=2))
            rc = rc or (5 if rounds[-1] else 0)
    finally:
        T["t_end"] = time.time()
        T["total_s"] = T["t_end"] - T["t_start"]
        b = T["batches"]
        T["grading_s"] = sum(x["seconds"] for x in b)
        T["judgments"] = sum(x["n"] for x in b)
        T["judgments_per_s"] = T["judgments"] / T["grading_s"] if T["grading_s"] else None
        timing_out.write_text(json.dumps(T, indent=2))
        print("JUDGE_TIMING", json.dumps({k: T.get(k) for k in ("engine_init_s", "grading_s", "judgments", "total_s")}),
              flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
