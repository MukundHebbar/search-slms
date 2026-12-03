#!/usr/bin/env bash
# Build the BrowseComp-Plus uv environments in home (shared by all nodes). Safe to rerun.
# Run on a compute node through slurm/setup.sbatch (the login node is Rocky 9; nodes are Ubuntu 22.04).
#   .venv        upstream uv.lock, Python 3.10: retriever, Qwen-Agent client, Qwen3-32B judge (+ flash-attn wheel)
#   .venv-serve  vLLM $BCP_VLLM_VERSION ($BCP_CUDA_VARIANT), Python 3.12: Qwen3.5 answering servers
# Also installs a Temurin JDK 21: the retriever imports pyserini even on the FAISS path.
# After this, never run `uv sync` or `uv run` in the upstream repo: they would remove flash-attn.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
[[ -w /scratch ]] || { echo "install_envs.sh: run on a compute node (slurm/setup.sbatch)" >&2; exit 1; }
mkdir -p "$UV_CACHE_DIR" "$MAS_HOME"/{third_party,tools,logs} "$MAS_RESULTS/setup"
log() { printf '\n[%(%F %T)T] == %s\n' -1 "$*"; }

log "1/5 upstream BrowseComp-Plus @ ${BCP_COMMIT:0:7} -> $BCP_REPO"
if [[ ! -d $BCP_REPO/.git ]]; then
  git init -q "$BCP_REPO"
  git -C "$BCP_REPO" remote add origin https://github.com/texttron/BrowseComp-Plus.git
  git -C "$BCP_REPO" fetch -q --depth 1 origin "$BCP_COMMIT"
  git -C "$BCP_REPO" checkout -q FETCH_HEAD
fi
[[ $(git -C "$BCP_REPO" rev-parse HEAD) == "$BCP_COMMIT" ]] || { echo "upstream is not at $BCP_COMMIT" >&2; exit 1; }

log "2/5 uv-managed CPython 3.10 and 3.12"
uv --version
uv python install 3.10 3.12

log "3/5 .venv from upstream uv.lock (Python 3.10) + flash-attn $BCP_FLASH_ATTN_VERSION"
( cd "$BCP_REPO" && uv sync --locked --managed-python --python 3.10 )
abi=$("$BCP_VENV/bin/python" -c 'import torch; assert torch.__version__.startswith("2.7."), torch.__version__; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')
fa="flash_attn-${BCP_FLASH_ATTN_VERSION}+cu12torch2.7cxx11abi${abi}-cp310-cp310-linux_x86_64.whl"
uv pip install --python "$BCP_VENV/bin/python" \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v${BCP_FLASH_ATTN_VERSION}/${fa}"

log "4/5 .venv-serve: vllm==$BCP_VLLM_VERSION ($BCP_CUDA_VARIANT), Python 3.12"
[[ -x $BCP_SERVE_VENV/bin/python ]] || uv venv --managed-python --python 3.12 "$BCP_SERVE_VENV"
uv pip install --python "$BCP_SERVE_VENV/bin/python" \
  --torch-backend "$BCP_CUDA_VARIANT" \
  --extra-index-url "https://wheels.vllm.ai/$BCP_VLLM_VERSION/$BCP_CUDA_VARIANT" \
  "vllm==$BCP_VLLM_VERSION"
"$BCP_SERVE_VENV/bin/python" - "$BCP_CUDA_VARIANT" <<'EOF'
import importlib.metadata as md, sys
v, t = md.version("vllm"), md.version("torch")
print("vllm", v, "| torch", t)
assert sys.argv[1] in v and sys.argv[1] in t, "vLLM/torch are not the expected CUDA variant"
EOF

log "5/5 Temurin JDK $BCP_JAVA_MAJOR -> $JAVA_HOME"
if [[ ! -x $JAVA_HOME/bin/java ]]; then
  tmp=$(mktemp -d "$MAS_SCRATCH/jdk.XXXX")
  curl -fsSL -o "$tmp/jdk.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/$BCP_JAVA_MAJOR/ga/linux/x64/jdk/hotspot/normal/eclipse"
  mkdir -p "$JAVA_HOME"
  tar -xzf "$tmp/jdk.tar.gz" -C "$JAVA_HOME" --strip-components=1
  rm -rf "$tmp"
fi
"$JAVA_HOME/bin/java" -version 2>&1 | head -1

log "record package lists and disk use"
uv pip freeze --python "$BCP_VENV/bin/python" > "$MAS_RESULTS/setup/venv.freeze.txt"
uv pip freeze --python "$BCP_SERVE_VENV/bin/python" > "$MAS_RESULTS/setup/venv-serve.freeze.txt"
du -sh "$BCP_VENV" "$BCP_SERVE_VENV" "$JAVA_HOME" "$HOME/.local/share/uv/python" 2>/dev/null || true
df -h "$HOME" | tail -1
log "done"
