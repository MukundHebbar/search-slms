# BrowseComp-Plus on Turing: paths, caches and pins. Single source of truth.
# Source in every job and interactive shell:
#   source ~/mas_slms/src/search/bcp/env.sh
# Home (shared by all nodes, 50 GB quota) holds code, uv venvs and small results.
# Scratch (/scratch/$USER on the compute node, node-local, purged after ~15 days) holds everything large.

# ---- Pins: change deliberately and note it in search/IMPLEMENTATION_PLAN.md ----
export BCP_COMMIT=046949032b0328319cc9a02663a759ec601d9402   # texttron/BrowseComp-Plus
export BCP_VLLM_VERSION=0.32.0   # newest release with a CUDA 12 build (0.33+ ship cu130 only)
export BCP_CUDA_VARIANT=cu129    # driver 570.211 = CUDA 12.8; 12.x runs via minor-version compat, cu130 does not
export BCP_FLASH_ATTN_VERSION=2.8.3   # prebuilt wheel for the locked torch 2.7 / cp310
export BCP_JAVA_MAJOR=21              # pyserini 1.2 needs Java 21; nodes ship Java 11
# i-DeepSearch observation masking (arXiv 2606.00408), run unmodified through ideepsearch/
export IDS_COMMIT=d60fff4e7bcdea50ddccf8fc6e037e768ced65dd           # i-DeepSearch/observation-masking
export IDS_TEVATRON_COMMIT=ed813dec48e6a146f35425b01fc33f9ee0f3aa78  # texttron/tevatron (their setup.sh clones HEAD)
export IDS_LUCENE_VERSION=9.9.1                                      # highlighter jars, as in their setup.sh
# ArcticSwarm (arXiv 2609.01870), run through arcticswarm/ with one retriever patch (arcticswarm/patches/)
export AS_COMMIT=5f364e2001a7a39595c55e7279f920c1b02c03e2            # Snowflake-AI-Research/ArcticSwarm

# Hugging Face revisions resolved on 2026-11-29. stage_assets.sh downloads exactly these.
declare -gA BCP_REV=(
  [Qwen/Qwen3.5-0.8B]=2fc06364715b967f1860aea9cf38778875588b17
  [Qwen/Qwen3.5-4B]=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  [Qwen/Qwen3.5-9B]=c202236235762e1c871ad0ccb60c8ee5ba337b9a
  [Qwen/Qwen3-32B]=9216db5781bf21249d130ec9da846c4624c16137
  [Qwen/Qwen3-Embedding-8B]=1d8ad4ca9b3dd8059ad90a75d4983776a23d44af
  [Qwen/Qwen3-0.6B]=c1899de289a04d12100db370d81485cdf75e47ca
  [Tevatron/browsecomp-plus]=144cff8e35b5eaef7e526346aa60774a9deb941f
  [Tevatron/browsecomp-plus-corpus]=b27b02bc3e45511b8b82a13e6f90ce761df726f6
  [Tevatron/browsecomp-plus-indexes]=b3f37f70c33829eb09d04784a54277a31871fd63
)

# ---- Home: code, envs, small results ----
export MAS_HOME="$HOME/mas_slms"
export MAS_SRC="$MAS_HOME/src"                  # rsync mirror of the laptop repo (push only)
export BCP_HOME="$MAS_SRC/search/bcp"
export BCP_REPO="$MAS_HOME/third_party/BrowseComp-Plus"   # pristine upstream checkout
export BCP_VENV="$BCP_REPO/.venv"               # locked env: retriever, client, judge
export BCP_SERVE_VENV="$BCP_REPO/.venv-serve"   # vLLM for Qwen3.5 answering
export MAS_RESULTS="$MAS_HOME/results"          # small durable outputs, pulled to the laptop
export MAS_DATA="$MAS_HOME/data"                # plaintext query TSVs: cluster only, never synced off
export MAS_LOGS="$MAS_HOME/logs"                # Slurm logs (submit jobs from $MAS_HOME)
export JAVA_HOME="$MAS_HOME/tools/jdk-$BCP_JAVA_MAJOR"

# ---- Scratch: models, data, caches, live runs ----
export MAS_SCRATCH="/scratch/$USER/mas_slms"
export HF_HOME="$MAS_SCRATCH/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_DISABLE_TELEMETRY=1
export BCP_INDEX_DIR="$MAS_SCRATCH/indexes"     # qwen3-embedding-8b/corpus.shard*.pkl
export BCP_DATA="$MAS_SCRATCH/data"             # decrypted dataset (plaintext)
export MAS_RUNS="$MAS_SCRATCH/runs"             # live trajectories and server logs
export IDS_REPO="$MAS_HOME/third_party/observation-masking"   # pristine i-DeepSearch checkout (home: code only)
export IDS_ROOT="$MAS_SCRATCH/ideepsearch"      # node-local: its uv venv (~8 GB), tevatron checkout, Lucene jars
export IDS_VENV="$IDS_ROOT/venv"
export AS_REPO="$MAS_HOME/third_party/ArcticSwarm"   # checkout @ AS_COMMIT + exactly arcticswarm/patches/*.patch
export AS_ROOT="$MAS_SCRATCH/arcticswarm"           # node-local: its uv venv (uv.lock pulls torch/docling for PDFs)
export AS_VENV="$AS_ROOT/venv"

# Keep every tool cache off the home quota.
export XDG_CACHE_HOME="$MAS_SCRATCH/cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_LINK_MODE=copy                        # cache (scratch) and venvs (home) are different filesystems
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv"
# FlashInfer compiles kernels at run time with the toolkit in CUDA_HOME (default /usr/local/cuda). That link
# differs per node (12.8 on node07/08, 13.5 on node09, whose 575 driver runs CUDA <= 12.9), so pin the
# node's CUDA 12 toolkit, matching our cu129 builds. On node07/08 this is the same 12.8 as before.
export CUDA_HOME=/usr/local/cuda-12
export CUDA_LIB_PATH="$CUDA_HOME/targets/x86_64-linux/lib"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONNOUSERSITE=1                       # ignore ~/.local/lib site-packages

export PATH="$HOME/.local/bin:$PATH"            # uv
[[ -x $JAVA_HOME/bin/java ]] && export PATH="$JAVA_HOME/bin:$PATH"

# Pinned snapshot directory for a staged repo: bcp_snapshot Qwen/Qwen3.5-4B [model|dataset]
bcp_snapshot() {
  local id=$1 type=${2:-model}
  echo "$HF_HUB_CACHE/${type}s--${id//\//--}/snapshots/${BCP_REV[$id]}"
}

if [[ ! -w /scratch ]]; then
  echo "env.sh: /scratch is not writable here (login node). Scratch paths are valid only inside jobs;" \
       "from the login node, node scratch is readable at /scratch/nodeNN/$USER." >&2
fi
