#!/usr/bin/env bash
# One model's answering run on one 4-GPU node (called by slurm/answer.sbatch).
#   GPU 0     retrievers: upstream MCP server via runner/retriever_server.py (2 processes, ports 8080-8081)
#   GPUs 1-3  one vLLM server each (ports 8000-8002); each trajectory stays on one server for prefix caching
#   driver    runner/run_answers.py in 4 processes; questions in flight sized to the KV cache (see below)
#   conditions one per model-call cap in BCP_CAPS (default "20 100"), run in turn on the same services: cN/
#   BCP_FORCE_ANSWER_TOKENS=T (default 0 = off): Qwen-Agent's trimming off, final answer forced once the
#              prompt would reach T tokens (the Tongyi client's scheme); conditions are then cN_fXk/
#   BCP_GET_DOCUMENT=1 (default 0): upstream's get_document tool as well as search (retriever --get-document,
#              driver --query-template QUERY_TEMPLATE, upstream's prompt that names both tools); suffix _doc
# Records timeline.tsv (every phase), GPU and vLLM metric samples, service logs and commands.
# Everything is copied to ~/mas_slms/results/RUN_ID/TAG at exit, including after a failure.
# Usage: [BCP_CAPS="20 100"] [BCP_FORCE_ANSWER_TOKENS=75000] [BCP_GET_DOCUMENT=1] answer.sh MODEL_ID RUN_ID [LIMIT]
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
MODEL=${1:?model id, e.g. Qwen/Qwen3.5-4B}; RUN_ID=${2:?run id}; LIMIT=${3:-0}
CONCURRENCY=${BCP_CONCURRENCY:-auto}   # auto: from each server's KV-cache capacity
FORCE=${BCP_FORCE_ANSWER_TOKENS:-0}
GETDOC=${BCP_GET_DOCUMENT:-0}
# tokens one conversation may hold in the KV cache: Qwen-Agent's 58K trimming limit plus output, or the
# forced-answer limit plus the last search result and the forced reply (up to max_tokens = 10,000)
CONV_TOKENS=${BCP_CONV_TOKENS:-$(( FORCE > 0 ? FORCE + 10000 : 60000 ))}
TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
RUN="$MAS_RUNS/$RUN_ID/$TAG"
OUT="$MAS_RESULTS/$RUN_ID/$TAG"
source "$BCP_HOME/runner/common.sh"   # timeline (ev), cleanup traps, vLLM start-up, readiness waits

ev job_start
IFS=, read -ra GPU <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
(( ${#GPU[@]} >= 2 )) || { echo "need at least 2 GPUs"; exit 1; }
NSERV=$(( ${#GPU[@]} - 1 ))
PORTS=(); for ((i = 0; i < NSERV; i++)); do PORTS+=($((8000 + i))); done

record_node_info "host: $(hostname -s)  job: ${SLURM_JOB_ID:-}  model: $MODEL  run: $RUN_ID  limit: $LIMIT  concurrency: $CONCURRENCY"

ev stage_start
bash "$BCP_HOME/setup/stage_assets.sh" answer > "$RUN/logs/stage.log" 2>&1
ev stage_end

write_manifest   # sets MANIFEST and QTSV

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
start_gpu_sampler

cd "$BCP_REPO"
# Upstream server through a launcher with two throughput fixes: a tool thread pool and exact
# inner-product search on the GPU (see runner/retriever_server.py). Same arguments as upstream.
# BCP_RETRIEVERS processes (default 2) share GPU 0 (about 18 GB each); the driver pins each worker to one,
# because one Python process cannot keep up with 100 trajectories (GIL-bound, measured 2026-11-30).
TOOL_THREADS=${BCP_TOOL_THREADS:-8}
NRET=${BCP_RETRIEVERS:-2}
RPORTS=(); RPIDS=()
: > "$RUN/services.txt"
for ((r = 0; r < NRET; r++)); do
  port=$((8080 + r)); RPORTS+=($port)
  RCMD=("$BCP_VENV/bin/python" "$BCP_HOME/runner/retriever_server.py" --searcher-type faiss
        --index-path "$BCP_INDEX_DIR/qwen3-embedding-8b/corpus.shard*.pkl"
        --model-name "$(bcp_snapshot Qwen/Qwen3-Embedding-8B)" --normalize
        --k 5 --snippet-max-tokens 512 --transport sse --port "$port")
  (( GETDOC )) && RCMD+=(--get-document)   # upstream flag: also register get_document (full document text)
  echo "retriever $port (GPU ${GPU[0]}, OMP_NUM_THREADS=3, BCP_TOOL_THREADS=$TOOL_THREADS): ${RCMD[*]}" >> "$RUN/services.txt"
  ev "retriever_${port}_launch"
  CUDA_VISIBLE_DEVICES=${GPU[0]} OMP_NUM_THREADS=3 BCP_TOOL_THREADS=$TOOL_THREADS "${RCMD[@]}" \
    > "$RUN/logs/retriever_$port.log" 2>&1 &
  RPIDS+=($!); PIDS+=($!)
done

for ((i = 0; i < NSERV; i++)); do start_vllm "$MODEL" "${GPU[i+1]}" "${PORTS[i]}" 0.92; done
WAITS=()
for ((r = 0; r < NRET; r++)); do
  wait_ready "retriever_${RPORTS[r]}" "http://127.0.0.1:${RPORTS[r]}/mcp" "${RPIDS[r]}" 1800 & WAITS+=($!)
done
for ((i = 0; i < NSERV; i++)); do
  wait_ready "vllm_${PORTS[i]}" "http://127.0.0.1:${PORTS[i]}/health" "${VPIDS[i]}" 1800 & WAITS+=($!)
done
for w in "${WAITS[@]}"; do wait "$w" || { tail -40 "$RUN"/logs/*.log; exit 1; }; done
ev services_ready

# Same ranked document IDs as the stock (sequential) server, replaying recorded queries concurrently.
REF="$MAS_RESULTS/retrieval_reference/stock_server_tools.jsonl"
if [[ -f $REF ]]; then
  ev retrieval_check_start
  CHECKS=()
  for p in "${RPORTS[@]}"; do
    "$BCP_VENV/bin/python" "$BCP_HOME/tools/check_retrieval.py" --url "http://127.0.0.1:$p/mcp" --reference "$REF" \
      --out "$RUN/retrieval_check_$p.json" --n 300 --concurrency 32 > "$RUN/logs/retrieval_check_$p.log" 2>&1 &
    CHECKS+=($!)
  done
  for c in "${CHECKS[@]}"; do wait "$c" || { echo "retrieval check failed"; cat "$RUN"/logs/retrieval_check_*.log; exit 1; }; done
  grep -h RETRIEVAL_CHECK "$RUN"/logs/retrieval_check_*.log
  ev retrieval_check_end
fi
MCP_URLS=$(printf 'http://127.0.0.1:%s/mcp,' "${RPORTS[@]}"); MCP_URLS=${MCP_URLS%,}

"$BCP_VENV/bin/python" "$BCP_HOME/runner/sample_metrics.py" --ports "$(IFS=,; echo "${PORTS[*]}")" \
  --interval 15 --out "$RUN/metrics/vllm_metrics.jsonl" &
PIDS+=($!)
snapshot_metrics "$RUN/metrics" start "${PORTS[@]}"

SERVERS=$(printf 'http://127.0.0.1:%s/v1,' "${PORTS[@]}"); SERVERS=${SERVERS%,}
# Questions in flight: each trajectory's context grows to CONV_TOKENS (above), and all of them must fit in
# the KV cache at once, or cached prefixes get evicted between turns and every call recomputes its whole
# prompt (measured with 100 in flight on 4B: cached share 33% -> 0%, call latency 9 s -> 80 s; r7's 100-call
# run, whose trimmed prompts reached 120K against a 60K sizing, had 126 preemptions on 4B). So per server =
# floor(KV tokens / CONV_TOKENS), from the vLLM startup log.
if [[ $CONCURRENCY == auto ]]; then
  KVMIN=$(for p in "${PORTS[@]}"; do kv_tokens "$p"; done | sort -n | head -1)
  PER_SERVER=$(( KVMIN / CONV_TOKENS )); (( PER_SERVER >= 1 )) || PER_SERVER=1
  CONCURRENCY=$(( PER_SERVER * NSERV )); (( CONCURRENCY <= 100 )) || CONCURRENCY=100
  echo "concurrency: auto = floor(min KV cache ${KVMIN} tokens / ${CONV_TOKENS}) = ${PER_SERVER} per server x ${NSERV} servers = ${CONCURRENCY}" \
    | tee -a "$RUN/services.txt"
fi
# Each model-call cap in BCP_CAPS (default "20 100") runs as its own condition, cN/, on these same services
# with the same questions in flight, so wall times compare like with like. The cap is Qwen-Agent's own
# setting (QWEN_AGENT_MAX_LLM_CALL_PER_RUN); the driver refuses to start if it did not take effect. Each
# condition starts from an empty vLLM prefix cache (POST /reset_prefix_cache, VLLM_SERVER_DEV_MODE=1).
# BCP_DRIVER_SHARDS processes (default 4) split the questions; one Python process cannot drive 100
# streaming trajectories plus their MCP sessions (GIL-bound at ~130% CPU, measured 2026-11-30).
read -ra CAPS <<< "${BCP_CAPS:-20 100}"
SHARDS=${BCP_DRIVER_SHARDS:-4}
# Context handling: Qwen-Agent's own trimming (default), or with BCP_FORCE_ANSWER_TOKENS trimming off through
# Qwen-Agent's setting QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS=0 and a forced final answer at that many tokens.
DENV=(); FARGS=(); SUFFIX=""
if (( FORCE > 0 )); then
  DENV=(QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS=0); FARGS=(--force-answer-tokens "$FORCE"); SUFFIX="_f$(( FORCE / 1000 ))k"
fi
if (( GETDOC )); then FARGS+=(--query-template QUERY_TEMPLATE); SUFFIX+="_doc"; fi
echo "conditions: ${CAPS[*]} model calls; tools: search$( (( GETDOC )) && echo " + get_document" ); context: $( (( FORCE > 0 )) && echo "no trimming, forced answer at $FORCE tokens" || echo "Qwen-Agent trimming" ); ${CONCURRENCY} in flight; ${SHARDS} driver processes" \
  | tee -a "$RUN/services.txt"
DRC=0
for CAP in "${CAPS[@]}"; do
  N="c$CAP$SUFFIX"; C="$RUN/$N"; mkdir -p "$C/logs"
  reset_prefix_cache "$N" "${PORTS[@]}"
  ev "${N}_prefix_cache_reset"
  snapshot_metrics "$C" start "${PORTS[@]}"
  DARGS=(--model "$MODEL" --servers "$SERVERS" --mcp-url "$MCP_URLS" --queries "$QTSV" --out "$C"
         --run-id "$RUN_ID/$N" --max-llm-calls "$CAP" --concurrency "$CONCURRENCY" --limit "$LIMIT"
         --num-shards "$SHARDS" "${FARGS[@]}")
  [[ -n ${BCP_ONLY_QIDS:-} ]] && DARGS+=(--only "$BCP_ONLY_QIDS")   # recovery runs: just these query ids
  T0=$(date +%s.%N)
  ev "${N}_driver_start"
  DPIDS=()
  for ((s = 0; s < SHARDS; s++)); do
    env QWEN_AGENT_MAX_LLM_CALL_PER_RUN="$CAP" "${DENV[@]}" "$BCP_VENV/bin/python" "$BCP_HOME/runner/run_answers.py" \
      "${DARGS[@]}" --shard "$s" > "$C/logs/driver_s$s.log" 2>&1 &
    DPIDS+=($!); PIDS+=($!)
  done
  rc=0
  for p in "${DPIDS[@]}"; do wait "$p" || rc=$?; done
  ev "${N}_driver_end"
  snapshot_metrics "$C" end "${PORTS[@]}"
  set +e
  env QWEN_AGENT_MAX_LLM_CALL_PER_RUN="$CAP" "${DENV[@]}" "$BCP_VENV/bin/python" "$BCP_HOME/runner/run_answers.py" \
    "${DARGS[@]}" --summarize-only --t0 "$T0" > "$C/logs/driver_summary.log" 2>&1
  src=$?
  set -e
  echo "$N: $(cat "$C/logs/driver_summary.log")"
  (( rc == 0 )) && rc=$src
  (( DRC == 0 )) && DRC=$rc
  rsync -a "$RUN/" "$OUT/" || true   # each finished condition reaches home before the next starts
done
exit $DRC
