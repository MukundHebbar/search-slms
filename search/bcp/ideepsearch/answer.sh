#!/usr/bin/env bash
# One model's i-DeepSearch run (observation masking, arXiv 2606.00408) on one 4-GPU node, with their code
# unmodified (pinned in env.sh, built by setup/install_ideepsearch.sh). Laid out for speed:
#   GPU 0     their search service (scripts/deploy_search_service.py, "dense" mode: Qwen3-Embedding-8B over the
#             same FAISS index and corpus as our other runs; top-15 results with highlighted 180-character
#             snippets, full documents for open/find), plus a vLLM server in the memory it leaves (port 8000)
#   GPUs 1-3  one vLLM server each (ports 8001-8003), the same vLLM and flags as our other runs
#   agent     their deploy_agent.py with their settings: their prompt and browser tools, Qwen3.5's own
#             tool-call template, masking window 4, 500 rounds, 8,192 tokens per call, temperature 1.0,
#             parallel tool calls on. Their launcher starts one worker per server URL and splits the questions
#             evenly across workers, so each server is listed in proportion to its KV-cache capacity.
# Condition directory c500_m4/: their output in agent/, converted by ideepsearch/convert.py into
# trajectories/, questions.jsonl, calls.jsonl, tools.jsonl, run_config.json and summary.json (judge.sh, score.py).
# Usage: ideepsearch/answer.sh MODEL_ID RUN_ID [LIMIT]
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
MODEL=${1:?model id, e.g. Qwen/Qwen3.5-4B}; RUN_ID=${2:?run id}; LIMIT=${3:-0}
K=${IDS_MASK_TURNS:-4}            # masking window: their run_agent.sh default
ROUNDS=500                        # their deploy_agent.py fixes max_rounds=500; recorded, not set
# KV tokens one conversation is budgeted when sizing the questions in flight. Their published masked runs
# reach prompts of p50 35K, p90 65K, max 80K tokens (4B; 9B smaller), so 50K keeps the cache from thrashing.
CONV_TOKENS=${IDS_CONV_TOKENS:-50000}
UTIL0=${IDS_GPU0_UTIL:-0.55}      # vLLM's share of GPU 0 (45 GB L40S); the embedding model holds about 17 GB
SPORT=8090
TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
RUN="$MAS_RUNS/$RUN_ID/$TAG"
OUT="$MAS_RESULTS/$RUN_ID/$TAG"
source "$BCP_HOME/runner/common.sh"   # timeline (ev), cleanup traps, vLLM start-up, readiness waits

ev job_start
[[ -x $IDS_VENV/bin/python ]] || { echo "no i-DeepSearch env on $(hostname -s): run setup.sbatch install_ideepsearch.sh there"; exit 1; }
[[ $(git -C "$IDS_REPO" rev-parse HEAD) == "$IDS_COMMIT" && -z $(git -C "$IDS_REPO" status --porcelain --untracked-files=no) ]] \
  || { echo "$IDS_REPO is not a pristine checkout of $IDS_COMMIT"; exit 1; }
IFS=, read -ra GPU <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
(( ${#GPU[@]} >= 2 )) || { echo "need at least 2 GPUs"; exit 1; }
record_node_info "host: $(hostname -s)  job: ${SLURM_JOB_ID:-}  model: $MODEL  run: $RUN_ID  limit: $LIMIT  agent: i-DeepSearch ${IDS_COMMIT:0:7}, masking window $K"

ev stage_start
bash "$BCP_HOME/setup/stage_assets.sh" answer > "$RUN/logs/stage.log" 2>&1
ev stage_end
write_manifest   # sets MANIFEST
N="c${ROUNDS}_m${K}"; C="$RUN/$N"; mkdir -p "$C/logs"
CORPUS="$(bcp_snapshot Tevatron/browsecomp-plus-corpus dataset)/data/*.parquet"
"$IDS_VENV/bin/python" "$BCP_HOME/ideepsearch/make_questions.py" --manifest "$MANIFEST" --limit "$LIMIT" \
  --dataset "$(bcp_snapshot Tevatron/browsecomp-plus dataset)/data/test-*.parquet" --out "$C/questions.parquet"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
start_gpu_sampler
: > "$RUN/services.txt"

# Their search service, configured as their start_search_service.sh "dense" mode does, on our staged copies.
SENV=(CUDA_VISIBLE_DEVICES="${GPU[0]}" GPU_IDS=0 SEARCHER_TYPE=dense OMP_NUM_THREADS=8
      DENSE_INDEX_PATH="$BCP_INDEX_DIR/qwen3-embedding-8b/corpus.shard*.pkl"
      DENSE_MODEL_NAME="$(bcp_snapshot Qwen/Qwen3-Embedding-8B)" CORPUS_PARQUET_PATH="$CORPUS"
      LUCENE_EXTRA_DIR="$IDS_ROOT/lucene")
echo "search (GPU ${GPU[0]}): cd $IDS_REPO && env ${SENV[*]} $IDS_VENV/bin/uvicorn scripts.deploy_search_service:app --host 127.0.0.1 --port $SPORT" >> "$RUN/services.txt"
ev search_launch
(cd "$IDS_REPO" && exec env "${SENV[@]}" "$IDS_VENV/bin/uvicorn" scripts.deploy_search_service:app \
  --host 127.0.0.1 --port "$SPORT") > "$RUN/logs/search.log" 2>&1 &
SPID=$!; PIDS+=($SPID)

for ((i = 1; i < ${#GPU[@]}; i++)); do start_vllm "$MODEL" "${GPU[i]}" $((8000 + i)) 0.92; done
wait_ready search "http://127.0.0.1:$SPORT/" "$SPID" 1800 || { tail -40 "$RUN/logs/search.log"; exit 1; }
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv >> "$RUN/metrics/gpu_after_search.csv" 2>&1 || true
start_vllm "$MODEL" "${GPU[0]}" 8000 "$UTIL0"   # after the search service, so its memory is already taken

PORTS=()
for ((i = 1; i < ${#GPU[@]}; i++)); do
  wait_ready "vllm_$((8000 + i))" "http://127.0.0.1:$((8000 + i))/health" "${VPIDS[i-1]}" 1800 \
    || { tail -40 "$RUN/logs/vllm_$((8000 + i)).log"; exit 1; }
  PORTS+=($((8000 + i)))
done
if wait_ready vllm_8000 http://127.0.0.1:8000/health "${VPIDS[-1]}" 1800; then
  PORTS=(8000 "${PORTS[@]}")
else
  echo "GPU 0's vLLM server did not start (see logs/vllm_8000.log); continuing on GPUs 1-$(( ${#GPU[@]} - 1 ))" | tee -a "$RUN/services.txt"
fi
ev services_ready

# Questions in flight per server = floor(KV tokens / CONV_TOKENS). Their launcher gives every worker the same
# concurrency and the same share of questions, so W = the smallest server's capacity, and each server's URL
# appears floor(capacity / W) times (interleaved).
declare -A CAPAC
W=0
for p in "${PORTS[@]}"; do
  c=$(( $(kv_tokens "$p") / CONV_TOKENS )); (( c >= 1 )) || c=1
  CAPAC[$p]=$c; (( W == 0 || c < W )) && W=$c
done
URLS=()
for ((r = 1; ; r++)); do
  added=0
  for p in "${PORTS[@]}"; do (( CAPAC[$p] / W >= r )) && { URLS+=("http://127.0.0.1:$p/v1"); added=1; }; done
  (( added )) || break
done
INFLIGHT=$(( ${#URLS[@]} * W ))
{ for p in "${PORTS[@]}"; do echo "server $p: KV $(kv_tokens "$p") tokens -> ${CAPAC[$p]} conversations at $CONV_TOKENS"; done
  echo "workers: ${#URLS[@]} (one per URL entry) x $W in flight each = $INFLIGHT; URLs: ${URLS[*]}"; } | tee -a "$RUN/services.txt"

"$BCP_VENV/bin/python" "$BCP_HOME/runner/sample_metrics.py" --ports "$(IFS=,; echo "${PORTS[*]}")" \
  --interval 15 --out "$RUN/metrics/vllm_metrics.jsonl" &
PIDS+=($!)
snapshot_metrics "$C" start "${PORTS[@]}"

AARGS=(deploy_agent.py --output_dir "$C/agent" --model_name_or_path "$(bcp_snapshot "$MODEL")"
       --served_model_name "$MODEL" --search_url "http://127.0.0.1:$SPORT"
       --dataset_name browsecomp_plus --data_path "$C/questions.parquet" --browser_backend local
       --reasoning_effort high --vllm_server_url "$(IFS=,; echo "${URLS[*]}")"
       --max_concurrency_per_worker "$W" --force_archive_after_turns "$K")
# Their workers print every reply and full tool result: the log stays on scratch; tail and errors are copied.
mkdir -p "$IDS_ROOT/agent_logs"
ALOG="$IDS_ROOT/agent_logs/${RUN_ID}_${TAG}_${N}.log"
echo "agent: cd $IDS_REPO && $IDS_VENV/bin/python ${AARGS[*]}  > $ALOG" >> "$RUN/services.txt"
T0=$(date +%s.%N)
ev "${N}_agent_start"
(cd "$IDS_REPO" && exec "$IDS_VENV/bin/python" "${AARGS[@]}") > "$ALOG" 2>&1 &
APID=$!; PIDS+=($APID)
rc=0; wait "$APID" || rc=$?
T1=$(date +%s.%N)
ev "${N}_agent_end"
snapshot_metrics "$C" end "${PORTS[@]}"
tail -n 200 "$ALOG" > "$C/logs/agent_tail.log"
grep -E -B2 -A12 "Traceback|attempt [0-9]+/[0-9]+ failed" "$ALOG" | tail -n 400 > "$C/logs/agent_errors.log" || true

CFG=$(printf '{"ids_commit": "%s", "tevatron_commit": "%s", "model": "%s", "servers": "%s", "args": {"concurrency": %d, "workers": %d, "per_worker": %d}, "conv_tokens": %d, "gpu0_vllm_util": "%s", "agent_log": "%s"}' \
  "$IDS_COMMIT" "$IDS_TEVATRON_COMMIT" "$MODEL" "${PORTS[*]}" "$INFLIGHT" "${#URLS[@]}" "$W" "$CONV_TOKENS" "$UTIL0" "$ALOG")
"$IDS_VENV/bin/python" "$BCP_HOME/ideepsearch/convert.py" --agent-dir "$C/agent" --out "$C" --corpus "$CORPUS" \
  --ids-repo "$IDS_REPO" --model "$MODEL" --mask-turns "$K" --max-rounds "$ROUNDS" --t0 "$T0" --t1 "$T1" \
  --config "$CFG" 2>&1 | tee "$C/logs/convert.log"
gzip -f "$C"/agent/node_*_shard_*.jsonl   # their raw records, kept compressed (the trajectories hold the same text)
exit $rc
