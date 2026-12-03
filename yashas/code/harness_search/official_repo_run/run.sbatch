#!/bin/bash
# Authors' Harness-Search on our 50 test questions with a Qwen3.5-9B policy. 2 GPUs:
#   GPU0: Qwen3-Embedding-8B (query embedding) + Qwen3-Reranker-0.6B (served under their 8B reranker name)
#   GPU1: Qwen3.5-9B policy / memory / auditor (their qwen_chat protocol)
# then the same Qwen3-32B judge (TP2) as our baseline.
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:2
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -J hs-official
#SBATCH -o %x-%j.out
set -euo pipefail
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
H=/scratch/$USER/browsecomp/hsrepo; M=/scratch/mukund.hebbar/mas_slms
export HF_HUB_OFFLINE=1 DATA_ROOT=$H/data
cd $H
pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
$DATA_ROOT/qdrant_server/bin/qdrant --config-path $DATA_ROOT/qdrant_server/config.yaml > $H/qdrant_run.log 2>&1 & pids+=($!)
EMB=$(ls -d $M/hf/hub/models--Qwen--Qwen3-Embedding-8B/snapshots/*/ | head -1)
RR=$(ls -d /scratch/$USER/browsecomp/hf/hub/models--Qwen--Qwen3-Reranker-0.6B/snapshots/*/ | head -1)
NINE=$(ls -d $M/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
CUDA_VISIBLE_DEVICES=0 ~/.venv/bin/vllm serve $EMB --served-model-name Qwen/Qwen3-Embedding-8B --runner pooling \
  --max-model-len 8192 --gpu-memory-utilization 0.55 --port 8012 > $H/embed_run.log 2>&1 & pids+=($!)
until curl -sf localhost:8012/v1/models > /dev/null; do sleep 5; done
CUDA_VISIBLE_DEVICES=0 ~/.venv/bin/vllm serve $RR --served-model-name Qwen/Qwen3-Reranker-8B --runner pooling \
  --max-model-len 8192 --gpu-memory-utilization 0.25 --port 8011 \
  --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' \
  > $H/rerank_run.log 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=1 ~/.venv/bin/vllm serve $NINE --served-model-name Qwen/Qwen3.5-9B --language-model-only \
  --max-model-len 32768 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --mamba-cache-mode align --reasoning-parser qwen3 --port 8000 > $H/policy_run.log 2>&1 & pids+=($!)
for p in 8011 8000; do until curl -sf localhost:$p/v1/models > /dev/null; do sleep 5; done; done
until curl -sf localhost:6333/collections > /dev/null; do sleep 2; done
stamp "services up"
OUT=$H/outputs/bcp50_qwen35_9b
QUERY_IDS="$(tr '\n' ' ' < ~/browsecomp/tts/data/test50.txt)" POLICY_MODEL=Qwen/Qwen3.5-9B POLICY_PROTOCOL=qwen_chat \
  POLICY_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_MODEL_API_KEY=EMPTY HS_ANSWER_ALL=1 PARALLEL=16 OUT=$OUT \
  PYTHON_BIN=$H/.venv/bin/python bash dataset_runs/run_browsecompplus.sh
stamp "harness-search done"
kill ${pids[@]}; wait ${pids[@]} 2>/dev/null || true; pids=()
JUDGE=$(ls -d $M/hf/hub/models--Qwen--Qwen3-32B/snapshots/*/ | head -1)
CUDA_VISIBLE_DEVICES=0,1 ~/.venv/bin/vllm serve $JUDGE --served-model-name Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8104 \
  --max-model-len 32768 --max-num-seqs 32 > $H/judge.log 2>&1 & pids+=($!)
until curl -sf localhost:8104/v1/models > /dev/null; do sleep 5; done
~/.venv/bin/python ~/browsecomp/tts/hs_official_judge.py $OUT/eval_results.partial.jsonl ~/browsecomp/tts/run2
stamp "all done"
