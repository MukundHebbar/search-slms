#!/usr/bin/env bash
# CPU-only preflight of the exact answering runner, writer, judge wrapper and scorer against a scripted
# mock LLM (tools/mock_llm.py, 3 "servers") and mock retriever (tools/mock_retriever.py, 2 processes).
# No GPUs, no models. Called by slurm/preflight_mock.sbatch; results in ~/mas_slms/results/OUT_NAME.
#   A  cap 100, 15 scripted questions through 4 driver shards: every end reason, truncation, routing
#   B  cap 7: the cap follows QWEN_AGENT_MAX_LLM_CALL_PER_RUN; a mismatched --max-llm-calls refuses to run
#   F  forced final answer at a 12,000-token limit (Qwen-Agent trimming off): answers, an ignored instruction,
#      a cut-off forced reply; F2: trimming off with no limit hit, a conversation past 58K tokens stays whole;
#      F': --force-answer-tokens with Qwen-Agent's trimming still on refuses to run
#   J  judge.py --mock-judge on A, with an injected batch failure and an unparsable verdict to reconcile
#   S  score.py on A; then tools/check_preflight.py asserts the expectations
# Usage: preflight_mock.sh OUT_NAME
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
NAME=${1:?output name}
P="$MAS_RESULTS/$NAME"; rm -rf "$P"; mkdir -p "$P"/{logs,data}
PY="$BCP_VENV/bin/python"; T="$BCP_HOME/tools"
PIDS=()
trap 'for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT

# ---- scripted questions: id -> scenario (see mock_llm.py)
"$PY" - "$P/data" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
sc = {"9001": "forever", "9002": "forever", "9003": "forever", "9004": "forever",
      "9005": "answer@3", "9006": "answer@3", "9007": "answer@3", "9008": "answer@1",
      "9009": "length@2", "9010": "noanswer@3", "9011": "ctx400@4", "9012": "toolerr@2",
      "9013": "hang@2", "9014": "answer@25", "9015": "answer@60",
      "9016": "badcall@2"}
sf = {"9101": "forever", "9102": "answer@3", "9103": "forceignore", "9104": "forcelength"}
sf2 = {"9105": "answer@30"}
q = lambda i: f"MOCKQID={i} Which archived figure matches every clue: a regional institution, three dated events and a renamed street?"
(d / "scenarios.json").write_text(json.dumps({**sc, **sf, **sf2}, indent=1))
(d / "queries.tsv").write_text("".join(f"{i}\t{q(i)}\n" for i in sc))
(d / "queries_b.tsv").write_text("".join(f"{i}\t{q(i)}\n" for i in ("9001", "9002", "9005")))
(d / "queries_f.tsv").write_text("".join(f"{i}\t{q(i)}\n" for i in sf))
(d / "queries_f2.tsv").write_text("".join(f"{i}\t{q(i)}\n" for i in sf2))
(d / "ground_truth.jsonl").write_text("".join(json.dumps({"query_id": i, "query": q(i), "answer": f"ANSWER-{i}"}) + "\n" for i in sc))
(d / "qrel_evidence.txt").write_text("".join(f"{i} Q0 {n} 1\n" for i in sc for n in (101, 102)))
(d / "manifest.json").write_text(json.dumps({"label": "mock", "query_ids": list(sc)}))
EOF

cd "$BCP_REPO"
"$PY" "$T/mock_llm.py" --ports 18000,18001,18002 --scenarios "$P/data/scenarios.json" \
  --queries "$P/data/queries.tsv" --log "$P/mock_llm_requests.jsonl" > "$P/logs/mock_llm.log" 2>&1 &
PIDS+=($!)
for port in 18080 18081; do
  "$PY" "$T/mock_retriever.py" --port "$port" > "$P/logs/mock_retriever_$port.log" 2>&1 & PIDS+=($!)
done
for port in 18000 18001 18002 18080 18081; do
  for _ in $(seq 60); do curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/" && break; sleep 1; done
done
SERVERS=http://127.0.0.1:18000/v1,http://127.0.0.1:18001/v1,http://127.0.0.1:18002/v1
MCP=http://127.0.0.1:18080/mcp,http://127.0.0.1:18081/mcp

drive() {  # COND CAP_ENV CAP_ARG QUERIES SHARDS CONCURRENCY [FORCE_ANSWER_TOKENS]
  local c=$1 out="$P/$1" rc=0 s
  mkdir -p "$out/logs"
  local args=(--model mock/model --servers "$SERVERS" --mcp-url "$MCP" --queries "$4" --out "$out" --run-id "mock/$c"
              --max-llm-calls "$3" --concurrency "$6" --num-shards "$5")
  local envs=(QWEN_AGENT_MAX_LLM_CALL_PER_RUN=$2 BCP_TOOL_TIMEOUT_S=6)
  if (( ${7:-0} > 0 )); then envs+=(QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS=0); args+=(--force-answer-tokens "$7"); fi
  local t0; t0=$(date +%s.%N)
  local dp=()
  for ((s = 0; s < $5; s++)); do
    env "${envs[@]}" "$PY" "$BCP_HOME/runner/run_answers.py" "${args[@]}" \
      --shard "$s" > "$out/logs/driver_s$s.log" 2>&1 & dp+=($!)
  done
  for p in "${dp[@]}"; do wait "$p" || rc=$?; done
  env "${envs[@]}" "$PY" "$BCP_HOME/runner/run_answers.py" "${args[@]}" --summarize-only --t0 "$t0" \
    > "$out/logs/driver_summary.log" 2>&1 || rc=$?
  echo "$c: drivers exit $rc; $(tail -1 "$out/logs/driver_summary.log")"
}

echo "[$(date +%T)] A: cap 100"; drive c100 100 100 "$P/data/queries.tsv" 4 12
echo "[$(date +%T)] B: cap 7";   drive c7 7 7 "$P/data/queries_b.tsv" 2 3
echo "[$(date +%T)] B': env cap 7 with --max-llm-calls 20 must refuse"
set +e
QWEN_AGENT_MAX_LLM_CALL_PER_RUN=7 "$PY" "$BCP_HOME/runner/run_answers.py" --model mock/model --servers "$SERVERS" \
  --mcp-url "$MCP" --queries "$P/data/queries_b.tsv" --out "$P/c_mismatch" --run-id mock/mismatch \
  --max-llm-calls 20 > "$P/logs/mismatch.log" 2>&1
echo "mismatch exit $?" | tee "$P/mismatch_exit.txt"
set -e

echo "[$(date +%T)] F: forced final answer at 12,000 tokens"; drive cF 100 100 "$P/data/queries_f.tsv" 2 4 12000
echo "[$(date +%T)] F2: trimming off, limit never reached";   drive cF2 100 100 "$P/data/queries_f2.tsv" 1 1 1000000
echo "[$(date +%T)] F': forced answer with Qwen-Agent's trimming on must refuse"
set +e
QWEN_AGENT_MAX_LLM_CALL_PER_RUN=100 "$PY" "$BCP_HOME/runner/run_answers.py" --model mock/model --servers "$SERVERS" \
  --mcp-url "$MCP" --queries "$P/data/queries_f.tsv" --out "$P/c_trim_on" --run-id mock/trim_on \
  --max-llm-calls 100 --force-answer-tokens 12000 > "$P/logs/trim_on.log" 2>&1
echo "trimming-on exit $?" | tee "$P/trim_on_exit.txt"
set -e

echo "[$(date +%T)] J: mock judge with injected faults"
set +e
BCP_MOCK_JUDGE_FAULTS="raise_first_batch,garbage=9006" "$PY" "$BCP_HOME/runner/judge.py" \
  --timing-out "$P/judge_timing.json" --input-dirs "$P/c100/trajectories" --retries 2 \
  --mock-judge "$P/judge_prompts.jsonl" -- \
  --ground_truth "$P/data/ground_truth.jsonl" --qrel_evidence "$P/data/qrel_evidence.txt" \
  --eval_dir "$P/evals" --model mock-judge --tensor_parallel_size 1 --batch_size 64 > "$P/logs/judge.log" 2>&1
echo "judge exit $?"
set -e
E=$(find "$P/evals" -type d -name trajectories | head -1)
mkdir -p "$P/c100/eval"; rsync -a "$E/" "$P/c100/eval/"

echo "[$(date +%T)] S: score"
"$PY" "$T/score.py" run "$P/c100" --manifest "$P/data/manifest.json" --label "mock cap 100" || true
"$PY" - "$P/data" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
(d / "manifest_f.json").write_text(json.dumps({"label": "mock F", "query_ids": ["9101", "9102", "9103", "9104"]}))
EOF
"$PY" "$T/score.py" run "$P/cF" --manifest "$P/data/manifest_f.json" --label "mock forced 12k" || true
"$PY" "$T/check_preflight.py" "$P"
