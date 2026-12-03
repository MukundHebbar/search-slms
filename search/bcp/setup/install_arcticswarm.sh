#!/usr/bin/env bash
# Build ArcticSwarm's environment from its own lock file. Safe to rerun.
# Run on the compute node that will answer (CPU only):
#   cd ~/mas_slms && sbatch -w node08 src/search/bcp/slurm/setup.sbatch install_arcticswarm.sh
#   $AS_REPO    their code @ AS_COMMIT (home) + exactly arcticswarm/patches/*.patch (one retriever class for the
#               `local` corpus backend, at the extension point their corpus_retriever.py documents); nothing else
#   $AS_VENV    `uv sync --frozen` of their uv.lock on uv-managed CPython 3.12 (the version they validate), with
#               their package installed editable from $AS_REPO. On node scratch: the lock includes torch and docling
#               for PDF reading (several GB), which the corpus benchmark never calls.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
[[ -w /scratch ]] || { echo "install_arcticswarm.sh: run on a compute node (slurm/setup.sbatch)" >&2; exit 1; }
mkdir -p "$UV_CACHE_DIR" "$AS_ROOT" "$MAS_HOME/third_party" "$MAS_RESULTS/setup"
log() { printf '\n[%(%F %T)T] == %s\n' -1 "$*"; }
PATCHES=("$BCP_HOME"/arcticswarm/patches/*.patch)

log "1/4 ArcticSwarm @ ${AS_COMMIT:0:7} -> $AS_REPO"
if [[ ! -d $AS_REPO/.git ]]; then
  git init -q "$AS_REPO"
  git -C "$AS_REPO" remote add origin https://github.com/Snowflake-AI-Research/ArcticSwarm.git
  git -C "$AS_REPO" fetch -q --depth 1 origin "$AS_COMMIT"
  git -C "$AS_REPO" checkout -q FETCH_HEAD
fi
[[ $(git -C "$AS_REPO" rev-parse HEAD) == "$AS_COMMIT" ]] || { echo "$AS_REPO is not at $AS_COMMIT" >&2; exit 1; }

log "2/4 patches: ${PATCHES[*]##*/}"
if [[ -z $(git -C "$AS_REPO" status --porcelain --untracked-files=no) ]]; then
  for p in "${PATCHES[@]}"; do git -C "$AS_REPO" apply --whitespace=nowarn "$p"; done
fi
bash "$BCP_HOME/arcticswarm/check_tree.sh"   # the tree must differ from AS_COMMIT by exactly the patches

log "3/4 venv: uv sync --frozen (their uv.lock), CPython 3.12 -> $AS_VENV"
(cd "$AS_REPO" && UV_PROJECT_ENVIRONMENT="$AS_VENV" uv sync --frozen --managed-python --python 3.12)

log "4/4 checks: CLI, patched backend, their CSV writer, our configs through their loader"
cd "$AS_REPO"
"$AS_VENV/bin/arcticswarm-eval" --help > /dev/null
"$AS_VENV/bin/python" - "$BCP_HOME/arcticswarm/conf" <<'EOF'
import sys
from types import SimpleNamespace
from arcticswarm.tools.corpus_retriever import HttpCorpusRetriever, LocalCorpusRetriever, build_corpus_retriever
from arcticswarm.eval.data.external.utils import write_unified_eval_csv  # noqa: F401  used by make_questions.py
from arcticswarm.run_config import load_run_config
r = build_corpus_retriever(SimpleNamespace(corpus_backend="local", corpus_local_path="http://127.0.0.1:8090"))
assert isinstance(r, HttpCorpusRetriever), type(r)
assert isinstance(build_corpus_retriever(SimpleNamespace(corpus_backend="local", corpus_local_path="x.jsonl")),
                  LocalCorpusRetriever)
conf = sys.argv[1]
for mode in ("single_agent", "swarm"):
    files = ["conf/bench/browsecomp_plus_qwen.yaml", f"{conf}/qwen35_9b_bcp.yaml"]
    if mode == "single_agent":
        files.append("conf/bench/browsecomp_plus_qwen_single_agent.yaml")
    files.append(f"{conf}/{mode}.yaml")
    rc = load_run_config(files, overrides=["web.corpus_local_path=http://127.0.0.1:8090"])  # unknown keys raise
    rc.to_arcticswarm_config()
    print(mode, "| swarm", rc.swarm.enabled, "| max_subagents", rc.swarm.max_subagents, "| turns",
          rc.llm.max_turns, "/", rc.llm.subagent_max_turns, "| compact", rc.llm.compact_tokens, "| max_tokens",
          rc.llm.max_tokens, "| T", rc.eval.timeout, "| parallel", rc.eval.parallel, "| backend",
          rc.web.corpus_backend, "| collapse_dup", rc.web.collapse_duplicate_tool_history,
          "| scorer off", rc.web.disable_source_scorer)
EOF
uv pip freeze --python "$AS_VENV/bin/python" > "$MAS_RESULTS/setup/arcticswarm_freeze_$(hostname -s).txt"
echo "ok: $AS_VENV ($(du -sh "$AS_VENV" | cut -f1)); freeze in $MAS_RESULTS/setup/"
