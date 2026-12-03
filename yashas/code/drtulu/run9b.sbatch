#!/bin/bash
# Qwen3.5-9B in the DR Tulu 2 harness on Mukund's 100 BrowseComp-Plus questions, their BM25 + webterminal tools,
# their vLLM flags (4 GPUs data parallel), their generation client and release sampling config.
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH -J drtulu-9b
#SBATCH -o %x-%j.out
set -euo pipefail
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
R=/scratch/$USER/browsecomp/drtulu2; C=$R/drtulu2-client; D=$R/data; B=$R/bin
export HF_HOME=/scratch/$USER/browsecomp/hf HF_HUB_OFFLINE=1 JAVA_HOME=/scratch/$USER/browsecomp/jdk21
export PATH=$B:$JAVA_HOME/bin:$PATH
CKPT=$(ls -d /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
[ -e $HF_HOME/hub/models--Qwen--Qwen3.5-9B ] || ln -s /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3.5-9B $HF_HOME/hub/
pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
cd $C
CUDA_VISIBLE_DEVICES=0,1,2,3 ~/.venv/bin/vllm serve $CKPT --served-model-name Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8000 --seed 0 \
  --dtype bfloat16 --max-model-len 262144 --gpu-memory-utilization 0.85 \
  --tensor-parallel-size 1 --data-parallel-size 4 --api-server-count 4 \
  --enable-prefix-caching --language-model-only --mamba-ssm-cache-dtype float32 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --attention-backend FLASH_ATTN > $R/vllm_9b.log 2>&1 & pids+=($!)
DRTULU2_CORPUS=$D/corpus.jsonl DRTULU2_INDEX=$D/bm25 $R/svc/bin/python -m uvicorn drtulu2.services.bm25_server:create_app \
  --factory --host 127.0.0.1 --port 1214 > $R/services_9b.log 2>&1 & pids+=($!)
until curl -fs --max-time 3 http://127.0.0.1:1214/health > /dev/null; do sleep 3; kill -0 ${pids[1]} || { tail -30 $R/services_9b.log; exit 1; }; done
stamp "search/terminal service up"
curl -fsS http://127.0.0.1:1214/search -H 'Content-Type: application/json' -d '{"mode":"query","query":"astronomy","num_results":2}' | head -c 400; echo
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 10; kill -0 ${pids[0]} || { tail -40 $R/vllm_9b.log; exit 1; }; done
stamp "model server up"
OUT=$R/runs/mukund100_qwen35_9b
DRTULU2_EVAL_PYTHON=$R/eval/bin/python ./eval.sh generate --benchmark browsecomp-plus --questions $D/mukund100.jsonl \
  --output $OUT --model Qwen/Qwen3.5-9B --model-url http://127.0.0.1:8000 --search-url http://127.0.0.1:1214 \
  --concurrency 32 2>&1 | tee $R/generate_9b.log
stamp "generation done"
ls -la $OUT
