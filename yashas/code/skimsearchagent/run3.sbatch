#!/bin/bash
# SkimSearchAgent, Qwen3.5-4B agent, search calls capped at 30, on 3 questions:
#   qwen3emb06b_qwen35_4b_s30        Qwen3-Embedding-0.6B top-10
#   rerank_qwen3_06b_qwen35_4b_s30   Qwen3-Embedding-0.6B top-100 -> Qwen3-Reranker-0.6B -> top-10
# then the official Qwen3-32B judge (mukund.hebbar's node08 copy).
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:3
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH -J ssa-run3
#SBATCH -o %x-%j.out
set -euo pipefail
cp ~/browsecomp/env_ssa.sh /scratch/$USER/browsecomp/env_ssa.sh
source /scratch/$USER/browsecomp/env_ssa.sh
cd $SSA_REPO
export PYTHONPATH=. HF_HUB_OFFLINE=0
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
LOGS=logs/run3 && mkdir -p $LOGS

# --- one-time prep (each step skips itself when already done) ---
git apply --check ~/browsecomp/ssa/search_cap.patch 2>/dev/null && git apply ~/browsecomp/ssa/search_cap.patch
cp ~/browsecomp/ssa/*.yaml configs/
[ -f data/browsecomp_plus/qrels/test.tsv ] || { python -m agent_search.tokens --seed; python scripts/stage_browsecomp_plus.py; }
stamp "corpus staged"
CUDA_VISIBLE_DEVICES=0 DENSE_SEQ_LENGTH=512 DENSE_DTYPE=bfloat16 python -m agent_search.evaluation.build_indexes \
  --dataset browsecomp_plus --retriever dense --index-root indexes --model Qwen/Qwen3-Embedding-0.6B > $LOGS/index.log 2>&1
stamp "index ready"

IDS=$LOGS/ids.txt
python - $IDS <<'PY'
import random, sys
import agent_search.evaluation.datasets as D
ids = [i.instance_id for i in D._DATASETS["browsecomp_plus"](limit=None)]
want = [i for q in ("624", "403", "1185") for i in ids if i == q or i.endswith(f"_{q}") or i.endswith(f"/{q}")]
pick = want if len(want) == 3 else random.Random(0).sample(ids, 3)
open(sys.argv[1], "w").write("\n".join(pick) + "\n"); print("questions:", pick, "of", len(ids))
PY
export HF_HUB_OFFLINE=1
rm -rf runs/ours/qwen35_4b_s30  # a fresh cell: resume would otherwise skip already-scored questions
for f in qwen3emb06b_qwen35_4b_s30 rerank_qwen3_06b_qwen35_4b_s30; do skimsearchagent validate configs/$f.yaml > $LOGS/validate_$f.log; done
stamp "configs valid"

pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES=0 $VLLM serve Qwen/Qwen3.5-4B --port 8000 --max-model-len 131072 --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen3 --gdn-prefill-backend triton \
  --enable-prefix-caching --mamba-cache-mode align --max-num-seqs 64 \
  > $LOGS/vllm_agent.log 2>&1 & pids+=($!)
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 10; kill -0 ${pids[0]} || { tail -30 $LOGS/vllm_agent.log; exit 1; }; done
stamp "agent server up"

CUDA_VISIBLE_DEVICES=1 skimsearchagent run configs/qwen3emb06b_qwen35_4b_s30.yaml dataset.only_instances=$IDS evaluation.workers=8 \
  > $LOGS/run_base.log 2>&1 & b=$!
CUDA_VISIBLE_DEVICES=2 skimsearchagent run configs/rerank_qwen3_06b_qwen35_4b_s30.yaml dataset.only_instances=$IDS evaluation.workers=8 \
  > $LOGS/run_rerank.log 2>&1 & r=$!
wait $b; stamp "base run done"
wait $r; stamp "rerank run done"
kill ${pids[0]}; wait ${pids[0]} 2>/dev/null || true

JUDGE=$(ls -d /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3-32B/snapshots/*/ | head -1)
CUDA_VISIBLE_DEVICES=0,1 $VLLM serve $JUDGE --served-model-name Qwen/Qwen3-32B --tensor-parallel-size 2 --port 8104 \
  --max-model-len 32768 --max-num-seqs 16 > $LOGS/vllm_judge.log 2>&1 & pids+=($!)
until curl -sf localhost:8104/v1/models > /dev/null; do sleep 10; kill -0 ${pids[-1]} || { tail -30 $LOGS/vllm_judge.log; exit 1; }; done
stamp "judge server up"
for D in $(find runs/ours/qwen35_4b_s30 -name rows.jsonl -printf '%h\n'); do
  OPENAI_API_KEY=EMPTY python -m agent_search.evaluation.llm_judge --results-dir $D \
    --judge-model Qwen/Qwen3-32B --judge-api-base http://127.0.0.1:8104/v1 \
    --judge-prompt bcp --tag officialbcp --workers 16 --max-tokens 16384 --unfinished-ok > $LOGS/judge_$(basename $(dirname $(dirname $D)))_$(basename $D).log 2>&1
  python - $D <<'PY'
import json, sys
d = sys.argv[1]; rows = [json.loads(l) for l in open(d + "/rows.jsonl")]
print(d)
for r in rows:
    steps = r.get("steps") or r.get("trajectory") or []
    print(f"  {r['instance_id']}: correct={r.get('judge_correct_officialbcp')} stopped={r.get('stopped')} "
          f"tools={r.get('tool_counts') or r.get('n_tool_calls')} answer={str(r.get('final_answer'))[:80]!r}")
print(f"  accuracy: {100 * sum(r.get('judge_correct_officialbcp') is True for r in rows) / len(rows):.1f}%")
PY
done
stamp "judged"
