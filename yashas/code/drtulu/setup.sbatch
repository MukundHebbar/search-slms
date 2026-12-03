#!/bin/bash
# DR Tulu 2 BrowseComp-Plus setup on node08 (no containers): static terminal tools, services venv
# (pyserini/literegistry BM25 + Java 21), eval venv (their pinned prime-rl/verifiers/renderers fork),
# corpus.jsonl (docid,url,text) from Tevatron/browsecomp-plus-corpus, their Lucene BM25 index, and
# the question file restricted to Mukund's 100 ids.
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -J drtulu-setup
#SBATCH -o %x-%j.out
set -euo pipefail
T=$SECONDS; stamp() { echo "[$(date +%T) +$((SECONDS-T))s] $*"; }
R=/scratch/$USER/browsecomp/drtulu2; C=$R/drtulu2-client; D=$R/data; B=$R/bin
export UV_CACHE_DIR=/scratch/$USER/browsecomp/uv-cache HF_HOME=/scratch/$USER/browsecomp/hf JAVA_HOME=/scratch/$USER/browsecomp/jdk21
export PATH=$B:$JAVA_HOME/bin:$HOME/.local/bin:$PATH
mkdir -p $R $D $B && rsync -a ~/browsecomp/drtulu/repo/ $R/

# static tools used inside their web terminal
[ -x $B/rg ] || curl -sL https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/ripgrep-14.1.1-x86_64-unknown-linux-musl.tar.gz | tar xz -C $B --strip-components=1 --wildcards '*/rg'
[ -x $B/xsv ] || curl -sL https://github.com/BurntSushi/xsv/releases/download/0.13.0/xsv-0.13.0-x86_64-unknown-linux-musl.tar.gz | tar xz -C $B
[ -x $B/pandoc ] || curl -sL https://github.com/jgm/pandoc/releases/download/3.6.4/pandoc-3.6.4-linux-amd64.tar.gz | tar xz -C $B --strip-components=2 --wildcards '*/bin/pandoc'
rg --version | head -1; xsv --version; pandoc --version | head -1
stamp "tools ready"

# services env (as in their Dockerfile)
cd $C
[ -x $R/svc/bin/python ] || uv venv -q --python 3.12 $R/svc
uv pip install -q --python $R/svc/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
uv pip install -q --python $R/svc/bin/python 'literegistry[bm25]==1.0.63' pyarrow huggingface-hub uvicorn fastapi
uv pip install -q --python $R/svc/bin/python --no-deps .
$R/svc/bin/python -c "from drtulu2.services.bm25_server import create_app; print('services import ok')"
stamp "services env ready"

# eval env (their installer, then requirements + package)
[ -x $R/eval/bin/python ] || uv venv -q --python 3.12 $R/eval
VIRTUAL_ENV=$R/eval ./install_scripts/install_prime_rl_fork.sh
uv pip install -q --python $R/eval/bin/python -r requirements.txt .
$R/eval/bin/python -c "from drtulu2.eval.generate import generate; from drtulu2.eval.grade import main; print('eval import ok')"
stamp "eval env ready"

# corpus + their BM25 index
if [ ! -s $D/corpus.jsonl ]; then
  ~/.venv/bin/python - $D/corpus.jsonl <<'PY'
import json, sys
from datasets import load_dataset
ds = load_dataset("Tevatron/browsecomp-plus-corpus", split="train")
with open(sys.argv[1], "w") as f:
    for r in ds:
        f.write(json.dumps({"docid": str(r["docid"]), "url": r.get("url") or "", "text": r["text"]}, ensure_ascii=False) + "\n")
print("docs", len(ds))
PY
fi
stamp "corpus ready ($(wc -l < $D/corpus.jsonl) docs)"
[ -d $D/bm25 ] || $R/svc/bin/python -m drtulu2.services.build_index $D/corpus.jsonl $D/bm25
stamp "bm25 index ready"

# Mukund's 100 questions in their question format
~/.venv/bin/python - $C/drtulu2/configs/evaluations/data/browsecomp-plus-830.jsonl ~/browsecomp/tts/data/mukund100.txt $D/mukund100.jsonl <<'PY'
import json, sys
src, ids_path, out = sys.argv[1:]
ids = {l.strip() for l in open(ids_path) if l.strip()}
rows = [json.loads(l) for l in open(src)]
keep = [r for r in rows if str(r["id"]) in ids]
open(out, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
print("questions", len(keep), "fields", sorted(keep[0].keys()))
PY
stamp "setup done"
