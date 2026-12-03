#!/bin/bash
# DR Tulu 2 4B in the official BrowseComp-Plus (qwen-agent style) harness, Mukund's settings, his 100 questions.
# GPU0: Qwen3-Embedding-8B retriever; GPU1,2: DR-Tulu2-4B servers. Then Qwen3-32B judge (TP2 on GPU1,2).
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH -J tulu-official
#SBATCH -o %x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=/scratch/mukund.hebbar/mas_slms
TULU=$(ls -d /scratch/$USER/browsecomp/hf/hub/models--allenai--DR-Tulu2-4B/snapshots/*/ | head -1)
OUT=~/browsecomp/tts/tulu_official && mkdir -p $OUT && cp ~/browsecomp/tts/run1/memory.json $OUT/
cd ~/browsecomp/tts
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
for g in 1; do
  CUDA_VISIBLE_DEVICES=0 ~/.venv/bin/vllm serve $TULU --served-model-name allenai/DR-Tulu2-4B --port 800$g \
    --max-model-len 131072 --reasoning-parser qwen3 --language-model-only --enable-prefix-caching --mamba-cache-mode align \
    --max-num-batched-tokens 16384 --gpu-memory-utilization 0.50 > $OUT/vllm_$g.log 2>&1 & pids+=($!)
done
for p in 8001; do until curl -sf localhost:$p/v1/models > /dev/null; do sleep 5; kill -0 ${pids[0]} || { tail -30 $OUT/vllm_1.log; exit 1; }; done; done
stamp "tulu servers up"
MODEL=allenai/DR-Tulu2-4B PORTS=8001 TEST_SET=mukund100 CONDS=baseline CUDA_VISIBLE_DEVICES=0 ~/.venv/bin/python tts.py run $OUT
stamp "episodes done"
~/.venv/bin/python - $OUT <<PY
import json, sys
E = [json.loads(l) for l in open(sys.argv[1] + "/episodes.jsonl")]
recs = [{"qid": e["qid"], "response": e["final"] or "", "stop_condition": e["end"], "tool_calls": {"search": len(e["searches"]), "get_document": len(e["opened"])},
         "turns": e["calls"], "gen_seconds": e["latency_s"]} for e in E]
json.dump(recs, open(sys.argv[1] + "/answers.json", "w"))
PY
stamp "episodes done; answers.json written (grade separately)"
