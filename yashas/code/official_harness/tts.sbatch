#!/bin/bash
# Quick test of the "teacher as experimenter" idea: learn on 100 train questions, test on 50 of Mukund's 100.
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=220G
#SBATCH --time=04:00:00
#SBATCH -J tts
#SBATCH -o %x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=/scratch/mukund.hebbar/mas_slms
NINE=$(ls -d $M/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
JUDGE=$(ls -d $M/hf/hub/models--Qwen--Qwen3-32B/snapshots/*/ | head -1)
OUT=~/browsecomp/tts/run1 && mkdir -p $OUT
cd ~/browsecomp/tts
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
for g in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g ~/.venv/bin/vllm serve $NINE --served-model-name Qwen/Qwen3.5-9B --port 800$g \
    --max-model-len 131072 --reasoning-parser qwen3 --language-model-only --enable-prefix-caching --mamba-cache-mode align \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml --max-num-batched-tokens 16384 --gpu-memory-utilization 0.92 \
    > $OUT/vllm_$g.log 2>&1 & pids+=($!)
done
for p in 8001 8002 8003; do until curl -sf localhost:$p/v1/models > /dev/null; do sleep 5; kill -0 ${pids[0]} || { tail -30 $OUT/vllm_1.log; exit 1; }; done; done
stamp "9B servers up"
[ -f $OUT/memory.json ] || CUDA_VISIBLE_DEVICES=0 ~/.venv/bin/python tts.py learn $OUT
stamp "learned"
CUDA_VISIBLE_DEVICES=0 ~/.venv/bin/python tts.py run $OUT
stamp "episodes done"
kill ${pids[@]}; wait ${pids[@]} 2>/dev/null || true; pids=()
CUDA_VISIBLE_DEVICES=0,1 ~/.venv/bin/vllm serve $JUDGE --served-model-name Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8104 \
  --max-model-len 32768 --max-num-seqs 32 > $OUT/vllm_judge.log 2>&1 & pids+=($!)
until curl -sf localhost:8104/v1/models > /dev/null; do sleep 5; kill -0 ${pids[0]} || { tail -30 $OUT/vllm_judge.log; exit 1; }; done
stamp "judge up"
~/.venv/bin/python tts_judge.py $OUT
stamp "all done"
