#!/bin/bash
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -J ssa-setup
#SBATCH -o %x-%j.out
set -euxo pipefail
cp ~/browsecomp/env_ssa.sh /scratch/$USER/browsecomp/env_ssa.sh
source /scratch/$USER/browsecomp/env_ssa.sh
[ -d $SSA_REPO ] || git clone https://github.com/ielab/skim-search-agent $SSA_REPO
cd $SSA_REPO
[ -d .venv ] || uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e ".[all]"
python -c "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)"
huggingface-cli download Qwen/Qwen3.5-4B > /dev/null && echo "got Qwen3.5-4B" || hf download Qwen/Qwen3.5-4B > /dev/null && echo "got Qwen3.5-4B (hf)"
echo SETUP_DONE
