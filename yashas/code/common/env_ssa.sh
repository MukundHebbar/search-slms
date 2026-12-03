# Source this on node08 to get the SkimSearchAgent environment.
export BCP_ROOT=/scratch/$USER/browsecomp
export SSA_REPO=$BCP_ROOT/skim-search-agent
export HF_HOME=$BCP_ROOT/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export UV_CACHE_DIR=$BCP_ROOT/uv-cache
export UV_PYTHON_INSTALL_DIR=$BCP_ROOT/uv-python
export JAVA_HOME=$BCP_ROOT/jdk21
export PATH=$JAVA_HOME/bin:$HOME/.local/bin:$PATH
export TMPDIR=$BCP_ROOT/tmp
mkdir -p $TMPDIR
# overlay env: small extras in .venv-fast, torch/vllm from ~/.venv (via a .pth file)
source $SSA_REPO/.venv-fast/bin/activate
export VLLM=$HOME/.venv/bin/vllm
