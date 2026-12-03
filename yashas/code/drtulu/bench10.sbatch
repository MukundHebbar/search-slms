#!/bin/bash
# DR Tulu 2 4B, its own harness, 10 questions: original vLLM flags vs + --mamba-cache-mode align (prefix caching for
# the hybrid Qwen3.5 architecture). Same node, GPUs, questions and concurrency for both arms.
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -J tulu-bench10
#SBATCH -o %x-%j.out
set -euo pipefail
R=/scratch/$USER/browsecomp/drtulu2; C=$R/drtulu2-client; D=$R/data; B=$R/bin
export HF_HOME=/scratch/$USER/browsecomp/hf HF_HUB_OFFLINE=1 JAVA_HOME=/scratch/$USER/browsecomp/jdk21 PATH=$B:/scratch/$USER/browsecomp/jdk21/bin:$PATH
CKPT=$(ls -d $HF_HOME/hub/models--allenai--DR-Tulu2-4B/snapshots/*/ | head -1)
head -10 $D/mukund100.jsonl > $D/mukund10.jsonl
cd $C
pids=(); trap "kill \${pids[@]} 2>/dev/null || true" EXIT
DRTULU2_CORPUS=$D/corpus.jsonl DRTULU2_INDEX=$D/bm25 $R/svc/bin/python -m uvicorn drtulu2.services.bm25_server:create_app \
  --factory --host 127.0.0.1 --port 1214 > $R/services_bench.log 2>&1 & pids+=($!)
until curl -fs --max-time 3 http://127.0.0.1:1214/health > /dev/null; do sleep 3; done
for arm in original align; do
  extra=""; [ $arm = align ] && extra="--mamba-cache-mode align"
  CUDA_VISIBLE_DEVICES=0,1 ~/.venv/bin/vllm serve $CKPT --served-model-name allenai/DR-Tulu2-4B --host 127.0.0.1 --port 8000 --seed 0 \
    --dtype bfloat16 --max-model-len 262144 --gpu-memory-utilization 0.85 --tensor-parallel-size 1 --data-parallel-size 2 --api-server-count 2 \
    --enable-prefix-caching --language-model-only --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --attention-backend FLASH_ATTN $extra > $R/vllm_bench_$arm.log 2>&1 & V=$!
  until curl -sf localhost:8000/v1/models > /dev/null; do sleep 5; kill -0 $V || { tail -30 $R/vllm_bench_$arm.log; exit 1; }; done
  rm -rf $R/runs/bench10_$arm; t0=$SECONDS
  DRTULU2_EVAL_PYTHON=$R/eval/bin/python ./eval.sh generate --benchmark browsecomp-plus --questions $D/mukund10.jsonl --output $R/runs/bench10_$arm \
    --model allenai/DR-Tulu2-4B --model-url http://127.0.0.1:8000 --search-url http://127.0.0.1:1214 --concurrency 10 > $R/generate_bench_$arm.log 2>&1
  echo "ARM $arm: wall $((SECONDS-t0))s for 10 questions"
  grep -oE "Prefix cache hit rate: [0-9.]+%" $R/vllm_bench_$arm.log | tail -1 | sed "s/^/ARM $arm: last /"
  kill $V; wait $V 2>/dev/null || true
  python3 ~/browsecomp/drtulu/extract_tulu.py $R/runs/bench10_$arm/artifacts/eval-0-local/trajectories/eval/step_0.jsonl ~/browsecomp/drtulu/bench10_$arm.json
  python3 ~/browsecomp/drtulu/tokens.py $R/runs/bench10_$arm/artifacts/eval-0-local/trajectories/eval/step_0.jsonl
done
