#!/bin/bash
# Qwen3-4B agent on a BrowseComp-Plus subset, with two retrievers side by side:
#   base:   Qwen3-Embedding-0.6B top-5
#   rerank: Qwen3-Embedding-0.6B top-50 -> Qwen3-Reranker-0.6B -> top-5
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH -J bcp-run
#SBATCH -o %x-%j.out
set -euo pipefail
source /scratch/$USER/browsecomp/env.sh
cd $BCP_REPO
cp ~/browsecomp/patch/*.py searcher/searchers/  # reranker searcher + --attn-implementation flag

N=${N:-30}
SUB=topics-qrels/queries_sub${N}.tsv
TAG=sub${N}
INDEX="indexes/qwen3-embedding-0.6b/corpus.shard*.pkl"
LOGS=logs/$TAG && mkdir -p $LOGS

python - <<PY
import random
rows = open("topics-qrels/queries.tsv").read().splitlines()
open("$SUB", "w").write("\n".join(random.Random(0).sample(rows, $N)) + "\n")
PY
echo "subset: $(wc -l < $SUB) queries -> $SUB"

pids=()
trap 'kill ${pids[@]} 2>/dev/null || true' EXIT

CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-4B --port 8000 \
  --enable-reasoning --reasoning-parser deepseek_r1 \
  --rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}' \
  --max-model-len 131072 > $LOGS/vllm.log 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=1 python searcher/mcp_server.py --searcher-type faiss \
  --index-path "$INDEX" --model-name Qwen/Qwen3-Embedding-0.6B --normalize \
  --attn-implementation sdpa --port 8081 > $LOGS/mcp_base.log 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=2 python searcher/mcp_server.py --searcher-type faiss-rerank \
  --index-path "$INDEX" --model-name Qwen/Qwen3-Embedding-0.6B --normalize \
  --attn-implementation sdpa --rerank-depth 50 --port 8080 > $LOGS/mcp_rerank.log 2>&1 & pids+=($!)

wait_port() { for i in $(seq 1 180); do (echo > /dev/tcp/127.0.0.1/$1) 2>/dev/null && return 0; sleep 10; done; echo "port $1 never came up"; exit 1; }
wait_port 8000; wait_port 8081; wait_port 8080
echo "servers up at $(date)"; T0=$SECONDS

python search_agent/qwen_client.py --model Qwen/Qwen3-4B --query $SUB \
  --mcp-url http://127.0.0.1:8081/mcp --output-dir runs/$TAG/qwen3-emb-0.6b/qwen3-4b > $LOGS/client_base.log 2>&1 & c1=$!
python search_agent/qwen_client.py --model Qwen/Qwen3-4B --query $SUB \
  --mcp-url http://127.0.0.1:8080/mcp --output-dir runs/$TAG/qwen3-emb-0.6b+rerank-0.6b/qwen3-4b > $LOGS/client_rerank.log 2>&1 & c2=$!
wait $c1; echo "base clients done in $((SECONDS-T0))s"
wait $c2; echo "rerank clients done in $((SECONDS-T0))s"
ls runs/$TAG/*/qwen3-4b | head -50
