#!/bin/bash
# Privileged self-teaching probe: 2 x Qwen3.5-9B servers (GPU0,1) + official 8B retriever (GPU2).
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:3
#SBATCH -c 24
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH -J drills
#SBATCH -o %x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=/scratch/mukund.hebbar/mas_slms
NINE=$(ls -d $M/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
EMB=$(ls -d $M/hf/hub/models--Qwen--Qwen3-Embedding-8B/snapshots/*/ | head -1)
OUT=~/browsecomp/analysis/drills_r11 && mkdir -p $OUT
pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/.venv/bin/vllm serve $NINE --served-model-name Qwen/Qwen3.5-9B --port 800$g \
    --max-model-len 40960 --reasoning-parser qwen3 --language-model-only --enable-prefix-caching \
    --mamba-cache-mode align --gpu-memory-utilization 0.90 --max-num-seqs 64 > $OUT/vllm_$g.log 2>&1 & pids+=($!)
done
for p in 8000 8001; do until curl -sf localhost:$p/v1/models > /dev/null; do sleep 5; kill -0 ${pids[0]} || { tail -30 $OUT/vllm_0.log; exit 1; }; done; done
echo "servers up after ${SECONDS}s"
cd ~/browsecomp/analysis
CUDA_VISIBLE_DEVICES=2 ~/.venv/bin/python drills.py traces_r11.jsonl "$M/indexes/qwen3-embedding-8b/corpus.shard*.pkl" $EMB \
  /scratch/yashas.kotre/browsecomp/skim-search-agent/data/browsecomp_plus/corpus.jsonl $OUT \
  http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1
echo "done after ${SECONDS}s"
