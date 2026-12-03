#!/bin/bash
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -J tulu-judge
#SBATCH -o %x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1
JUDGE=$(ls -d /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3-32B/snapshots/*/ | head -1)
~/.venv/bin/vllm serve $JUDGE --served-model-name Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8104 \
  --max-model-len 40960 --max-num-seqs 32 > ~/browsecomp/drtulu/judge_vllm.log 2>&1 & P=$!
trap "kill $P 2>/dev/null || true" EXIT
until curl -sf localhost:8104/v1/models > /dev/null; do sleep 5; kill -0 $P || { tail -30 ~/browsecomp/drtulu/judge_vllm.log; exit 1; }; done
~/.venv/bin/python ~/browsecomp/drtulu/judge_tulu.py "$@"
