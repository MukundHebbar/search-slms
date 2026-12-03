#!/usr/bin/env bash
# Grade one model's run with the official judge (Qwen3-32B, tensor parallel over all allocated GPUs,
# batch 64, thinking off), one engine for all of the run's conditions (c20/, c100/, ...; or a run with
# trajectories/ at the top, like r6). Called by slurm/judge.sbatch, normally on the node that answered.
# Records timeline_judge.tsv, per-batch judge timing and reconciliation, GPU samples; copies evals home.
# Usage: judge.sh RUN_ID TAG [COND...]      e.g. judge.sh bcp_u100_s42_r7 qwen3.5-4b        (all conditions)
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
RUN_ID=${1:?run id}; TAG=${2:?model tag}; shift 2
RUN="$MAS_RUNS/$RUN_ID/$TAG"
OUT="$MAS_RESULTS/$RUN_ID/$TAG"
mkdir -p "$RUN"/{logs,metrics}
TL="$RUN/timeline_judge.tsv"
[[ -f $TL ]] || printf 'event\tepoch\tiso\n' > "$TL"
ev() { printf '%s\t%s\t%s\n' "$1" "$(date +%s.%N)" "$(date -Is)" >> "$TL"; echo "[$(date +%T)] $1"; }

CONDS=("$@")
if (( ${#CONDS[@]} == 0 )); then
  for d in "$OUT"/c*/trajectories; do [[ -d $d ]] && CONDS+=("$(basename "$(dirname "$d")")"); done
  [[ -d $OUT/trajectories ]] && CONDS+=(".")
fi
(( ${#CONDS[@]} )) || { echo "no trajectories under $OUT"; exit 1; }

PIDS=()
finish() {
  local rc=$? c
  trap - TERM
  for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null || true; done
  ev judge_job_end
  for c in "${CONDS[@]}"; do
    local e="$MAS_SCRATCH/evals/$RUN_ID/$TAG/$c/trajectories"
    [[ $c == . ]] && e="$MAS_SCRATCH/evals/$RUN_ID/$TAG/trajectories"
    [[ -d $e ]] && { mkdir -p "$OUT/$c/eval"; rsync -a "$e/" "$OUT/$c/eval/"; }
  done
  rsync -a "$TL" "$RUN/judge_timing.json" "$OUT/" 2>/dev/null || true
  rsync -a "$RUN/logs/" "$OUT/logs/"; rsync -a "$RUN/metrics/" "$OUT/metrics/"
  echo "exit=$rc; evals in $OUT/{$(IFS=,; echo "${CONDS[*]}")}/eval"
}
trap finish EXIT
trap 'exit 143' TERM   # scancel / time limit: still copy results home

ev judge_job_start
# Home holds the authoritative trajectories (including any merged recovery runs); judge exactly those.
DIRS=()
for c in "${CONDS[@]}"; do
  mkdir -p "$RUN/$c/trajectories"
  rsync -a "$OUT/$c/trajectories/" "$RUN/$c/trajectories/"
  echo "$c: $(find "$RUN/$c/trajectories" -maxdepth 1 -name 'run_*.json' | wc -l) trajectories to grade"
  DIRS+=("$RUN/$c/trajectories")
done

ev stage_start
bash "$BCP_HOME/setup/stage_assets.sh" judge > "$RUN/logs/stage_judge.log" 2>&1
ev stage_end

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
IFS=, read -ra GPU <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 > "$RUN/metrics/gpu_judge.csv" 2>/dev/null &
PIDS+=($!)

cd "$BCP_REPO"
ev judge_start
set +e
"$BCP_VENV/bin/python" "$BCP_HOME/runner/judge.py" --timing-out "$RUN/judge_timing.json" \
  --input-dirs "$(IFS=,; echo "${DIRS[*]}")" --retries 2 -- \
  --ground_truth "$BCP_DATA/browsecomp_plus_decrypted.jsonl" \
  --qrel_evidence "$BCP_REPO/topics-qrels/qrel_evidence.txt" \
  --eval_dir "$MAS_SCRATCH/evals" \
  --model "$(bcp_snapshot Qwen/Qwen3-32B)" \
  --tensor_parallel_size "${#GPU[@]}" --batch_size 64 --max_output_tokens 4096 \
  > "$RUN/logs/judge.log" 2>&1
JRC=$?
set -e
ev judge_end
grep -E 'Accuracy|Recall|Calibration|JUDGE_TIMING|Evaluated|\[judge\]' "$RUN/logs/judge.log" || tail -30 "$RUN/logs/judge.log"
exit $JRC
