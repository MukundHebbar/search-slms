#!/bin/bash
# Authors' Harness-Search: client venv, BrowseComp-Plus queries + chunked corpus, Qdrant binary,
# BM25 + Qdrant(Qwen3-Embedding-8B) index over 1,144,886 chunks. 2 GPUs (embedding server only).
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:2
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -J hs-setup
#SBATCH -o %x-%j.out
set -euo pipefail
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
H=/scratch/$USER/browsecomp/hsrepo
mkdir -p $H && rsync -a ~/browsecomp/hs_official/repo/ $H/
cd $H
export UV_CACHE_DIR=/scratch/$USER/browsecomp/uv-cache HF_HOME=/scratch/$USER/browsecomp/hf DATA_ROOT=$H/data
[ -x .venv/bin/python ] || ~/.local/bin/uv venv -q --python 3.12 .venv
~/.local/bin/uv pip install -q --python .venv/bin/python -r requirements-client.txt
.venv/bin/python -c "import harness_search.config, runner.evaluate; print('client imports ok')"
stamp "client env ready"
# queries + chunked corpus
bash scripts/download_data.sh browsecompplus
ls -la $DATA_ROOT/queries/browsecompplus/
stamp "data ready"
# qdrant binary
if [ ! -x $DATA_ROOT/qdrant_server/bin/qdrant ]; then
  mkdir -p $DATA_ROOT/qdrant_server/bin && curl -sL https://github.com/qdrant/qdrant/releases/latest/download/qdrant-x86_64-unknown-linux-musl.tar.gz | tar xz -C $DATA_ROOT/qdrant_server/bin
fi
cat > $DATA_ROOT/qdrant_server/config.yaml <<CFG
storage:
  storage_path: $DATA_ROOT/qdrant_storage
service:
  host: 127.0.0.1
  http_port: 6333
  grpc_port: 6334
telemetry_disabled: true
CFG
pids=(); trap 'kill ${pids[@]} 2>/dev/null || true' EXIT
$DATA_ROOT/qdrant_server/bin/qdrant --config-path $DATA_ROOT/qdrant_server/config.yaml > $H/qdrant.log 2>&1 & pids+=($!)
until curl -sf localhost:6333/collections > /dev/null; do sleep 2; done
stamp "qdrant up"
EMB=$(ls -d /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3-Embedding-8B/snapshots/*/ | head -1)
CUDA_VISIBLE_DEVICES=0,1 ~/.venv/bin/vllm serve $EMB --served-model-name Qwen/Qwen3-Embedding-8B --runner pooling \
  --max-model-len 8192 --data-parallel-size 2 --gpu-memory-utilization 0.90 --port 8012 > $H/embed.log 2>&1 & pids+=($!)
until curl -sf localhost:8012/v1/models > /dev/null; do sleep 5; kill -0 ${pids[-1]} || { tail -30 $H/embed.log; exit 1; }; done
stamp "embedding server up"
INDEX_CONCURRENCY=32 bash scripts/build_dataset_indexes.sh browsecompplus
stamp "indexes built"
