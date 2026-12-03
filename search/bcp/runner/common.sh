# Shared by the answering runs (runner/answer.sh, ideepsearch/answer.sh): timeline, cleanup on exit,
# vLLM start-up, readiness waits and metric snapshots. Source after env.sh, with RUN (live run directory on
# scratch) and OUT (results directory in home) set; it creates both, starts the timeline and installs the
# EXIT/TERM traps that copy everything home, also after a failure or a Slurm time limit.
mkdir -p "$RUN"/{logs,metrics} "$OUT"
TL="$RUN/timeline.tsv"
[[ -f $TL ]] || printf 'event\tepoch\tiso\n' > "$TL"
ev() { printf '%s\t%s\t%s\n' "$1" "$(date +%s.%N)" "$(date -Is)" >> "$TL"; echo "[$(date +%T)] $1"; }

PIDS=()   # every background process; killed by finish()
finish() {  # Slurm sends SIGKILL 30 s after SIGTERM, so copy first, then bound the shutdown wait
  local rc=$? alive
  trap - TERM
  ev shutdown_start
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  rsync -a "$RUN/" "$OUT/" || true
  for _ in $(seq 20); do
    alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    (( alive )) || break; sleep 1
  done
  for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null || true; done
  ev shutdown_end
  rsync -a "$RUN/" "$OUT/" || true
  echo "exit=$rc; results in $OUT"
}
trap finish EXIT
trap 'exit 143' TERM   # scancel / time limit: still run finish() so results reach home

record_node_info() {  # HEADER: one line describing the run, then GPUs, CPUs and memory
  { echo "$1"
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
    lscpu | grep -E 'Model name|^CPU\(s\)'; free -g | head -2; } > "$RUN/metrics/node_info.txt" 2>&1
}

start_gpu_sampler() {  # GPU utilisation and memory every 10 s
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu \
    --format=csv -l 10 > "$RUN/metrics/gpu.csv" 2>/dev/null &
  PIDS+=($!)
}

# vLLM serving flags common to every answering run (model, port and memory share are per server)
VLLM_FLAGS=(--host 127.0.0.1 --max-model-len 131072 --reasoning-parser qwen3 --language-model-only
            --enable-prefix-caching --max-num-batched-tokens 16384 --enable-prompt-tokens-details)
VPIDS=()
start_vllm() {  # MODEL GPU PORT MEM_UTIL: one server on one GPU; command recorded in services.txt
  local model=$1 gpu=$2 port=$3 util=$4 snap
  snap=$(bcp_snapshot "$model")
  local args=(--served-model-name "$model" "${VLLM_FLAGS[@]}" --gpu-memory-utilization "$util")
  echo "vllm (GPU $gpu, VLLM_SERVER_DEV_MODE=1 for /reset_prefix_cache): $BCP_SERVE_VENV/bin/vllm serve $snap --port $port ${args[*]}" >> "$RUN/services.txt"
  ev "vllm_${port}_launch"
  CUDA_VISIBLE_DEVICES=$gpu VLLM_SERVER_DEV_MODE=1 "$BCP_SERVE_VENV/bin/vllm" serve "$snap" --port "$port" "${args[@]}" \
    > "$RUN/logs/vllm_$port.log" 2>&1 &
  VPIDS+=($!); PIDS+=($!)
}

wait_ready() {  # NAME URL PID TIMEOUT_S: record the moment the service answers HTTP 200
  local t0 code; t0=$(date +%s)
  while :; do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$2" || true)
    [[ $code == 200 ]] && break
    kill -0 "$3" 2>/dev/null || { echo "$1 exited during startup (see logs)"; return 1; }
    (( $(date +%s) - t0 < $4 )) || { echo "$1 not ready after $4 s"; return 1; }
    sleep 2
  done
  ev "${1}_ready"
}

kv_tokens() {  # PORT: KV-cache capacity in tokens, from that server's vLLM start-up log
  grep -h -o 'GPU KV cache size: [0-9,]* tokens' "$RUN/logs/vllm_$1.log" | tr -dc '0-9'; echo
}

snapshot_metrics() {  # DIR NAME PORT...: Prometheus metrics of each server, e.g. at a condition's start and end
  local dir=$1 name=$2 p; shift 2
  for p in "$@"; do curl -s "http://127.0.0.1:$p/metrics" > "$dir/vllm_${name}_$p.prom" || true; done
}

reset_prefix_cache() {  # LABEL PORT...: start a condition from an empty prefix cache (VLLM_SERVER_DEV_MODE=1)
  local label=$1 p r; shift
  for p in "$@"; do
    r=$(curl -s -m 60 -X POST "http://127.0.0.1:$p/reset_prefix_cache" || true)
    echo "$label: reset_prefix_cache :$p -> ${r:-no response}" | tee -a "$RUN/services.txt"
  done
}

write_manifest() {  # the fixed 100-question sample: sets MANIFEST (query ids, home) and QTSV (plaintext, home)
  MANIFEST="$MAS_RESULTS/manifests/bcp_test_u100_seed42.json"
  QTSV="$MAS_DATA/bcp_test_u100_seed42.tsv"
  "$BCP_VENV/bin/python" "$BCP_HOME/tools/make_manifest.py" \
    --decrypted "$BCP_DATA/browsecomp_plus_decrypted.jsonl" --queries-tsv "$BCP_DATA/queries.tsv" \
    --dataset-revision "${BCP_REV[Tevatron/browsecomp-plus]}" --manifest-out "$MANIFEST" --tsv-out "$QTSV"
  ev manifest_ready
}
