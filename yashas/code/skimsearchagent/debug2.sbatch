#!/bin/bash
# One question, one config, with vLLM logging every request and output, to see the raw turns.
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -J ssa-debug
#SBATCH -o %x-%j.out
set -euo pipefail
source /scratch/$USER/browsecomp/env_ssa.sh
cd $SSA_REPO
export PYTHONPATH=. HF_HUB_OFFLINE=1
L=logs/debug2 && rm -rf $L runs/debug2 && mkdir -p $L
head -1 logs/run3/ids.txt > $L/ids.txt
CUDA_VISIBLE_DEVICES=0 $VLLM serve Qwen/Qwen3.5-4B --port 8000 --max-model-len 131072 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --gdn-prefill-backend triton \
  --enable-prefix-caching --mamba-cache-mode align \
  > $L/vllm.log 2>&1 & V=$!
trap 'kill $V 2>/dev/null || true' EXIT
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 5; kill -0 $V || { tail -30 $L/vllm.log; exit 1; }; done
echo "server up after ${SECONDS}s"
PYTHONPATH=.:$HOME/browsecomp/ssa/dumphook OPENAI_DUMP=$PWD/$L/dump.jsonl CUDA_VISIBLE_DEVICES=1 timeout 900 skimsearchagent run configs/qwen3emb06b_qwen35_4b_s30.yaml \
  dataset.only_instances=$L/ids.txt output.runs_dir=runs/debug2 > $L/run.log 2>&1 || true
echo "run done after ${SECONDS}s"
