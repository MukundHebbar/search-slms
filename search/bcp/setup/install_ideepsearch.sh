#!/usr/bin/env bash
# Build i-DeepSearch's environment the way their setup.sh does, but pinned. Safe to rerun.
# Run on the compute node that will answer (CPU only):
#   cd ~/mas_slms && sbatch -w node07 src/search/bcp/slurm/setup.sbatch install_ideepsearch.sh
#   $IDS_REPO           their code @ IDS_COMMIT (home; pristine, never edited)
#   $IDS_VENV           uv venv on uv-managed CPython 3.12 with their pyproject (`uv pip install -e .`,
#                       including its vllm==0.13.0 pin, which is not used: we serve with our own vLLM)
#                       + tevatron @ IDS_TEVATRON_COMMIT (editable), as their setup.sh does
#   $IDS_ROOT/lucene    lucene-{highlighter,queries,memory} jars for their search service's snippet highlighter
# The venv lives on node scratch (about 8 GB; home has a 50 GB quota), so build it on each node that answers.
# Their setup.sh also downloads the dataset, corpus and indexes into the checkout; we point their search
# service at the copies stage_assets.sh keeps on scratch, through the variables their code reads.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
[[ -w /scratch ]] || { echo "install_ideepsearch.sh: run on a compute node (slurm/setup.sbatch)" >&2; exit 1; }
mkdir -p "$UV_CACHE_DIR" "$IDS_ROOT/lucene" "$MAS_HOME/third_party" "$MAS_RESULTS/setup"
log() { printf '\n[%(%F %T)T] == %s\n' -1 "$*"; }

pinned_checkout() {  # URL COMMIT DIR: shallow fetch of exactly COMMIT; refuse a dirty or moved tree
  local url=$1 commit=$2 dir=$3
  if [[ ! -d $dir/.git ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q FETCH_HEAD
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$commit" ]] || { echo "$dir is not at $commit" >&2; exit 1; }
  [[ -z $(git -C "$dir" status --porcelain --untracked-files=no) ]] || { echo "$dir has local changes" >&2; exit 1; }
}

log "1/5 i-DeepSearch @ ${IDS_COMMIT:0:7} -> $IDS_REPO"
pinned_checkout https://github.com/i-DeepSearch/observation-masking.git "$IDS_COMMIT" "$IDS_REPO"

log "2/5 tevatron @ ${IDS_TEVATRON_COMMIT:0:7} -> $IDS_ROOT/tevatron"
pinned_checkout https://github.com/texttron/tevatron.git "$IDS_TEVATRON_COMMIT" "$IDS_ROOT/tevatron"

log "3/5 venv: their pyproject + tevatron (CPython 3.12, torch for CUDA 12.8 = the node driver)"
[[ -x $IDS_VENV/bin/python ]] || uv venv --managed-python --python 3.12 "$IDS_VENV"
uv pip install --python "$IDS_VENV/bin/python" --torch-backend cu128 -e "$IDS_REPO" -e "$IDS_ROOT/tevatron"

log "4/5 Lucene $IDS_LUCENE_VERSION jars -> $IDS_ROOT/lucene"
for a in highlighter queries memory; do
  f="$IDS_ROOT/lucene/lucene-$a-$IDS_LUCENE_VERSION.jar"
  [[ -s $f ]] && continue
  curl -fsSL --retry 3 -o "$f.tmp" \
    "https://repo1.maven.org/maven2/org/apache/lucene/lucene-$a/$IDS_LUCENE_VERSION/lucene-$a-$IDS_LUCENE_VERSION.jar"
  mv "$f.tmp" "$f"
done
ls -l "$IDS_ROOT/lucene"

log "5/5 checks: imports their search service and agent need, torch CUDA build, Qwen3.5 chat template"
cd "$IDS_REPO"
LUCENE_EXTRA_DIR="$IDS_ROOT/lucene" HF_HUB_OFFLINE=1 "$IDS_VENV/bin/python" - <<'EOF'
import os, sys
import torch, transformers, faiss, duckdb, tevatron
from utils.data_utils import setup_jar
setup_jar(os.environ["LUCENE_EXTRA_DIR"])          # what their search service does before pyserini/jnius
from jnius import autoclass
autoclass("org.apache.lucene.search.uhighlight.UnifiedHighlighter")
from tevatron.retriever.driver.encode import DenseModel  # noqa: F401  their DenseSearcher's encoder
from gpt_oss.tools.simple_browser import SimpleBrowserTool  # noqa: F401  their browser tool
from tools.browser import BrowserPool  # noqa: F401
from tools.context_management import _auto_archive_old_results  # noqa: F401
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| transformers", transformers.__version__)
assert torch.version.cuda and torch.version.cuda.startswith("12."), torch.version.cuda
for m in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"):
    tok = transformers.AutoTokenizer.from_pretrained(m)   # their agent builds prompts with this template
    t = tok.chat_template or ""
    print(m, "template has <tool_call>/<function=:", "<tool_call>" in t, "<function=" in t)
EOF
uv pip freeze --python "$IDS_VENV/bin/python" > "$MAS_RESULTS/setup/ideepsearch_freeze_$(hostname -s).txt"
echo "ok: $IDS_VENV ($(du -sh "$IDS_VENV" | cut -f1)); freeze in $MAS_RESULTS/setup/"
