#!/usr/bin/env bash
# One ArcticSwarm condition (arXiv 2609.01870) for Qwen3.5-9B on one 4-GPU node: their code at AS_COMMIT plus
# one retriever patch (arcticswarm/patches/), their eval CLI and configs, our questions and retrieval.
#   GPU 0     arcticswarm/retriever.py: Qwen3-Embedding-8B over the upstream FAISS index through BrowseComp-Plus's
#             FaissSearcher. web_search -> top-k documents with upstream's 512-token snippets; web_fetch -> top-k
#             full documents for a query (ArcticSwarm's corpus fetch takes a query, not a document id)
#   GPUs 1-3  one vLLM server each (ports 8001-8003) with the paper's serving flags (App. G.2: 262,144-token window,
#             16,384 batched tokens, 512 sequences, FlashInfer, prefix caching, async scheduling, seed 0, qwen3
#             reasoning and qwen3_xml tool-call parsers) and an fp8 KV cache as in their README launch: on 48 GB
#             L40S a bf16 cache holds about 0.7M tokens per server, too few for several swarm questions each.
#             A 262K window needs a whole GPU, so GPU 0 (the embedding model) serves no model.
#   agent     arcticswarm-eval -c their conf/bench/browsecomp_plus_qwen.yaml -c conf/qwen35_9b_bcp.yaml
#             [-c their conf/bench/browsecomp_plus_qwen_single_agent.yaml] -c conf/MODE.yaml, one question per
#             server at a time (their least-connections pool). Their per-question judge points at a closed port
#             and is not used: runner/judge.sh grades trajectories/ (written by convert.py) with Qwen3-32B.
# One job = one condition, with its own directory RUN_ID/qwen3.5-9b/COND/ (scratch, copied home on exit):
# timeline.tsv, services.txt, logs/ (retriever, vLLM servers, agent), metrics/, their output in arcticswarm/,
# retrieval.jsonl (every retrieval request), then trajectories/, questions.jsonl, calls.jsonl, tools.jsonl,
# run_config.json, summary.json (convert.py). Grade with judge.sh RUN_ID qwen3.5-9b COND.
# The question CSV holds plaintext questions and answers: $MAS_DATA/arcticswarm/ (cluster only, mode 600).
# Usage: arcticswarm/answer.sh MODE RUN_ID COND [OFFSET [LIMIT]] [-- [LAYER.yaml ...] [KEY=VALUE ...]]
#   MODE single_agent | swarm; OFFSET/LIMIT select manifest positions (default all 100);
#   LAYER.yaml after -- are further config layers from arcticswarm/conf/, merged after MODE.yaml in the order given
#   (e.g. swarm_budget.yaml); KEY=VALUE are extra arcticswarm-eval overrides (e.g. eval.timeout=9000), applied last.
#   Both are recorded in services.txt.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
MODE=${1:?mode: single_agent or swarm}; RUN_ID=${2:?run id}; COND=${3:?condition name}; shift 3
OFFSET=0; LIMIT=0
[[ ${1:-} =~ ^[0-9]+$ ]] && { OFFSET=$1; shift; }
[[ ${1:-} =~ ^[0-9]+$ ]] && { LIMIT=$1; shift; }
[[ ${1:-} == -- ]] && shift
LAYERS=(); EXTRA=()
for a in "$@"; do
  if [[ $a == *.yaml ]]; then LAYERS+=("$a"); else EXTRA+=("$a"); fi
done
[[ $MODE == single_agent || $MODE == swarm ]] || { echo "mode must be single_agent or swarm" >&2; exit 2; }
for l in "${LAYERS[@]}"; do
  [[ -f $BCP_HOME/arcticswarm/conf/$l ]] || { echo "no config layer arcticswarm/conf/$l" >&2; exit 2; }
done
MODEL=Qwen/Qwen3.5-9B
SPORT=8090
TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
RUN="$MAS_RUNS/$RUN_ID/$TAG/$COND"     # the condition directory: services and agent of this job only
OUT="$MAS_RESULTS/$RUN_ID/$TAG/$COND"
for d in "$RUN" "$OUT"; do   # a condition runs once: clear a failed attempt, never results
  [[ -e $d/arcticswarm/report.json ]] && { echo "$d already holds results: use a new RUN_ID or COND" >&2; exit 1; }
  rm -rf "$d"
done
source "$BCP_HOME/runner/common.sh"   # timeline (ev), cleanup traps, vLLM start-up, readiness waits

# The paper's serving flags (App. G.2) + fp8 KV cache (their README launch); start_vllm adds model, port, memory.
VLLM_FLAGS=(--host 127.0.0.1 --max-model-len 262144 --max-num-batched-tokens 16384 --max-num-seqs 512
            --dtype bfloat16 --kv-cache-dtype fp8 --language-model-only --attention-backend FLASHINFER
            --async-scheduling --seed 0 --reasoning-parser qwen3 --enable-auto-tool-choice
            --tool-call-parser qwen3_xml --enable-prefix-caching --enable-prompt-tokens-details)

ev job_start
[[ -x $AS_VENV/bin/arcticswarm-eval ]] || { echo "no ArcticSwarm env on $(hostname -s): run setup.sbatch install_arcticswarm.sh there"; exit 1; }
bash "$BCP_HOME/arcticswarm/check_tree.sh"
IFS=, read -ra GPU <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
(( ${#GPU[@]} >= 2 )) || { echo "need at least 2 GPUs"; exit 1; }
record_node_info "host: $(hostname -s)  job: ${SLURM_JOB_ID:-}  model: $MODEL  run: $RUN_ID  cond: $COND  mode: $MODE  offset: $OFFSET  limit: $LIMIT  agent: ArcticSwarm ${AS_COMMIT:0:7} + patches"

ev stage_start
bash "$BCP_HOME/setup/stage_assets.sh" answer > "$RUN/logs/stage.log" 2>&1
ev stage_end
write_manifest   # sets MANIFEST
C="$RUN"
QCSV="$MAS_DATA/arcticswarm/${RUN_ID}_${COND}.csv"
"$AS_VENV/bin/python" "$BCP_HOME/arcticswarm/make_questions.py" --decrypted "$BCP_DATA/browsecomp_plus_decrypted.jsonl" \
  --manifest "$MANIFEST" --offset "$OFFSET" --limit "$LIMIT" --out "$QCSV" | tee "$C/logs/questions.log"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
start_gpu_sampler
: > "$RUN/services.txt"

RCMD=("$BCP_VENV/bin/python" "$BCP_HOME/arcticswarm/retriever.py"
      --index-path "$BCP_INDEX_DIR/qwen3-embedding-8b/corpus.shard*.pkl"
      --model-name "$(bcp_snapshot Qwen/Qwen3-Embedding-8B)" --snippet-tokenizer "$(bcp_snapshot Qwen/Qwen3-0.6B)"
      --snippet-max-tokens 512 --port "$SPORT" --log "$C/retrieval.jsonl")
echo "retriever (GPU ${GPU[0]}, OMP_NUM_THREADS=8): ${RCMD[*]}" >> "$RUN/services.txt"
ev retriever_launch
(cd "$BCP_REPO" && CUDA_VISIBLE_DEVICES=${GPU[0]} OMP_NUM_THREADS=8 exec "${RCMD[@]}") > "$RUN/logs/retriever.log" 2>&1 &
SPID=$!; PIDS+=($SPID)

PORTS=()
# 0.88 of the GPU: with 16,384-token batches, prefill needs 0.4-0.8 GB buffers beyond vLLM's start-up profile;
# at 0.95 the first single-agent run hit CUDA OOM and the engine died (2026-12-03). KV stays ~1.15M tokens.
for ((i = 1; i < ${#GPU[@]}; i++)); do start_vllm "$MODEL" "${GPU[i]}" $((8000 + i)) 0.88; PORTS+=($((8000 + i))); done
wait_ready retriever "http://127.0.0.1:$SPORT/" "$SPID" 1800 || { tail -40 "$RUN/logs/retriever.log"; exit 1; }
for ((i = 0; i < ${#PORTS[@]}; i++)); do
  wait_ready "vllm_${PORTS[i]}" "http://127.0.0.1:${PORTS[i]}/health" "${VPIDS[i]}" 1800 \
    || { tail -40 "$RUN/logs/vllm_${PORTS[i]}.log"; exit 1; }
done
ev services_ready
for p in "${PORTS[@]}"; do echo "server $p: KV $(kv_tokens "$p") tokens"; done | tee -a "$RUN/services.txt"

"$BCP_VENV/bin/python" "$BCP_HOME/runner/sample_metrics.py" --ports "$(IFS=,; echo "${PORTS[*]}")" \
  --interval 15 --out "$RUN/metrics/vllm_metrics.jsonl" &
PIDS+=($!)
snapshot_metrics "$C" start "${PORTS[@]}"

URLS=$(printf 'http://127.0.0.1:%s/v1,' "${PORTS[@]}"); URLS=${URLS%,}
CFGS=(-c conf/bench/browsecomp_plus_qwen.yaml -c "$BCP_HOME/arcticswarm/conf/qwen35_9b_bcp.yaml")
[[ $MODE == single_agent ]] && CFGS+=(-c conf/bench/browsecomp_plus_qwen_single_agent.yaml)
for l in "$MODE.yaml" "${LAYERS[@]}"; do CFGS+=(-c "$BCP_HOME/arcticswarm/conf/$l"); done
OVR=("llm.agent_model_base_url=$URLS" "web.corpus_local_path=http://127.0.0.1:$SPORT" "eval.csv_path=$QCSV"
     "eval.output=$C/arcticswarm" "eval.judge_model=unused" "eval.judge_model_base_url=http://127.0.0.1:9/v1"
     "${EXTRA[@]}")
# Their settings file. Every model call goes to our vLLM servers; their CLI still requires an Anthropic key, so
# the key is a placeholder and both closed-model endpoints point at a closed local port: a stray Claude or
# OpenAI call fails at once on this node instead of leaving the cluster. base_url must look like their
# Anthropic default ("anthropic" in it): Agent._make_llm_client replaces exactly such a URL with the vLLM
# endpoint for Qwen clients (the source scorer and compactor build theirs from base_url).
cat > "$C/settings.json" <<'JSON'
{"api_key": "unused-local-vllm-only", "base_url": "http://127.0.0.1:9/anthropic",
 "openai_api_key": "unused-local-vllm-only", "openai_base_url": "http://127.0.0.1:9/v1"}
JSON
echo "agent: cd $AS_REPO && ARCTICSWARM_SETTINGS_PATH=$C/settings.json $AS_VENV/bin/arcticswarm-eval ${CFGS[*]} ${OVR[*]}" >> "$RUN/services.txt"
T0=$(date +%s.%N)
ev "${COND}_agent_start"
(cd "$AS_REPO" && ARCTICSWARM_SETTINGS_PATH="$C/settings.json" exec "$AS_VENV/bin/arcticswarm-eval" "${CFGS[@]}" "${OVR[@]}") \
  > "$C/logs/agent.log" 2>&1 &
APID=$!; PIDS+=($APID)
# Fail fast if a model server dies (process gone, or /health failing 3 times in a row): their runner would
# otherwise record every remaining question as a connection error within a minute or two.
(
  fails=()
  while kill -0 "$APID" 2>/dev/null; do
    for i in "${!PORTS[@]}"; do
      if kill -0 "${VPIDS[i]}" 2>/dev/null && curl -sf --max-time 30 "http://127.0.0.1:${PORTS[i]}/health" >/dev/null; then
        fails[i]=0
      else
        fails[i]=$(( ${fails[i]:-0} + 1 ))
        if (( fails[i] >= 3 )); then
          ev "vllm_${PORTS[i]}_dead"; echo "vLLM server ${PORTS[i]} is down: stopping the agent" >&2
          kill "$APID"; exit 0
        fi
      fi
    done
    sleep 20
  done
) &
PIDS+=($!)
rc=0; wait "$APID" || rc=$?
T1=$(date +%s.%N)
ev "${COND}_agent_end"
snapshot_metrics "$C" end "${PORTS[@]}"

if [[ -f $BCP_HOME/arcticswarm/convert.py ]]; then
  "$AS_VENV/bin/python" "$BCP_HOME/arcticswarm/convert.py" --as-out "$C/arcticswarm" --retrieval-log "$C/retrieval.jsonl" \
    --out "$C" --mode "$MODE" --model "$MODEL" --t0 "$T0" --t1 "$T1" --services "$RUN/services.txt" 2>&1 | tee "$C/logs/convert.log"
fi
exit $rc
