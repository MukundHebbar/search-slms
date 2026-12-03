#!/bin/bash
# SkimSearchAgent, Qwen3.5-4B agent (search calls capped at 30), N random questions, 4 GPUs:
#   GPU0: agent server for qwen3emb06b_qwen35_4b_s30        GPU2: its Qwen3-Embedding-0.6B retriever
#   GPU1: agent server for rerank_qwen3_06b_qwen35_4b_s30   GPU3: its retriever + Qwen3-Reranker-0.6B
# then the official Qwen3-32B judge (TP2 on GPU0,1). Every stage is timestamped for scaling estimates.
# Usage: sbatch --nodelist=nodeXX --export=ALL,N=15 ssa/runN.sbatch
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH -J ssa-runN
#SBATCH -o %x-%j.out
set -euo pipefail
N=${N:-15}; WORKERS=${WORKERS:-$N}
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
export BCP_ROOT=/scratch/$USER/browsecomp
SRC=turing.iiit.ac.in:/scratch/node08/$USER/browsecomp

# --- first run on a node: copy the node08 setup over (same paths), link Mukund's models ---
if [ ! -x $BCP_ROOT/skim-search-agent/.venv-fast/bin/python ]; then
  mkdir -p $BCP_ROOT/hf/hub
  rsync -a $SRC/env_ssa.sh $BCP_ROOT/
  rsync -a --exclude runs --exclude logs $SRC/skim-search-agent $BCP_ROOT/
  rsync -a $SRC/hf/hub/models--Qwen--Qwen3-Embedding-0.6B $SRC/hf/hub/models--Qwen--Qwen3-Reranker-0.6B $BCP_ROOT/hf/hub/
  stamp "copied setup from node08"
fi
for m in Qwen3.5-4B; do [ -e $BCP_ROOT/hf/hub/models--Qwen--$m ] || ln -s /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--$m $BCP_ROOT/hf/hub/; done
cp ~/browsecomp/env_ssa.sh $BCP_ROOT/env_ssa.sh
source $BCP_ROOT/env_ssa.sh
cd $SSA_REPO
cp ~/browsecomp/ssa/*.yaml configs/
export PYTHONPATH=. HF_HUB_OFFLINE=1
TAG=n${N}; LOGS=logs/$TAG; RUNS=runs/ours/qwen35_4b_s30_$TAG
rm -rf $LOGS $RUNS && mkdir -p $LOGS
IDS=$LOGS/ids.txt
python - $IDS $N <<'PY'
import random, sys
import agent_search.evaluation.datasets as D
ids = [i.instance_id for i in D._DATASETS["browsecomp_plus"](limit=None)]
pick = random.Random(0).sample(ids, int(sys.argv[2]))
open(sys.argv[1], "w").write("\n".join(pick) + "\n"); print("questions:", pick)
PY
stamp "prep done"

pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
serve() {  # gpu port log
  CUDA_VISIBLE_DEVICES=$1 $VLLM serve Qwen/Qwen3.5-4B --port $2 --max-model-len 131072 --gpu-memory-utilization 0.90 \
    --reasoning-parser qwen3 --gdn-prefill-backend triton --enable-prefix-caching --mamba-cache-mode align \
    --max-num-seqs 64 > $LOGS/$3.log 2>&1 & pids+=($!)
}
serve 0 8000 vllm_base; serve 1 8001 vllm_rerank
for p in 8000 8001; do until curl -sf localhost:$p/v1/models > /dev/null; do sleep 5; done; done
stamp "agent servers up"

CUDA_VISIBLE_DEVICES=2 skimsearchagent run configs/qwen3emb06b_qwen35_4b_s30.yaml dataset.only_instances=$IDS \
  evaluation.workers=$WORKERS model.api_base=http://127.0.0.1:8000/v1 output.runs_dir=$RUNS/qwen3emb06b > $LOGS/run_base.log 2>&1 & b=$!
CUDA_VISIBLE_DEVICES=3 skimsearchagent run configs/rerank_qwen3_06b_qwen35_4b_s30.yaml dataset.only_instances=$IDS \
  evaluation.workers=$WORKERS model.api_base=http://127.0.0.1:8001/v1 output.runs_dir=$RUNS/rerank_qwen3_06b > $LOGS/run_rerank.log 2>&1 & r=$!
# sample server throughput every 30 s while the agents run
( while kill -0 $b 2>/dev/null || kill -0 $r 2>/dev/null; do
    for s in base rerank; do grep "Engine 000" $LOGS/vllm_$s.log | tail -1 | sed "s/^/$(date +%T) $s /"; done; sleep 30
  done ) > $LOGS/throughput.log 2>&1 &
wait $b; stamp "base run done"
wait $r; stamp "rerank run done"
kill ${pids[@]}; wait ${pids[@]} 2>/dev/null || true; pids=()

JUDGE=$(ls -d /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3-32B/snapshots/*/ | head -1)
CUDA_VISIBLE_DEVICES=0,1 $VLLM serve $JUDGE --served-model-name Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8104 \
  --max-model-len 32768 --max-num-seqs 32 > $LOGS/vllm_judge.log 2>&1 & pids+=($!)
until curl -sf localhost:8104/v1/models > /dev/null; do sleep 5; kill -0 ${pids[0]} || { tail -30 $LOGS/vllm_judge.log; exit 1; }; done
stamp "judge server up"
for D in $(find $RUNS -name rows.jsonl -printf '%h\n'); do
  OPENAI_API_KEY=EMPTY python -m agent_search.evaluation.llm_judge --results-dir $D \
    --judge-model Qwen/Qwen3-32B --judge-api-base http://127.0.0.1:8104/v1 \
    --judge-prompt bcp --tag officialbcp --workers 32 --max-tokens 16384 --unfinished-ok > $LOGS/judge_$(basename $D).log 2>&1
  stamp "judged $(basename $D)"
done
for D in $(find $RUNS -name rows.jsonl -printf '%h\n'); do echo "== $D"; python scripts/leaderboard_row.py $D; done
python ~/browsecomp/ssa/summ.py $RUNS
stamp "all done"
