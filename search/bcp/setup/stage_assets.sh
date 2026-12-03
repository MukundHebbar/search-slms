#!/usr/bin/env bash
# Stage pinned BrowseComp-Plus assets on THIS node's scratch. Idempotent: rerun at any time;
# files already present are skipped. Measured jobs call it first, so a job that lands on an
# unstaged node pays the download as setup time, which the ledger records.
#
# Usage: stage_assets.sh ROLE...     ROLE = smoke | answer | judge | all (default: all)
#   smoke   Qwen3.5-0.8B (environment check)
#   answer  Qwen3.5-4B, Qwen3.5-9B, Qwen3-Embedding-8B, Qwen3-0.6B tokenizer (search snippets),
#           corpus, qwen3-embedding-8b FAISS index, decrypted queries
#   judge   Qwen3-32B, decrypted queries
#   all     answer + judge
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
[[ -w /scratch ]] || { echo "stage_assets.sh: run on a compute node" >&2; exit 1; }

HF="$BCP_SERVE_VENV/bin/hf"   # recent huggingface_hub with parallel Xet downloads
PY="$BCP_VENV/bin/python"     # locked env: datasets 4.0 and the upstream decrypt script
for b in "$HF" "$PY"; do [[ -x $b ]] || { echo "missing $b: run slurm/setup.sbatch first" >&2; exit 1; }; done

NODE=$(hostname -s)
LEDGER="$MAS_SCRATCH/STAGED.tsv"
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$BCP_INDEX_DIR" "$BCP_DATA" "$MAS_RESULTS/staging"
[[ -f $LEDGER ]] || printf 'asset\trevision\tbytes\tseconds\tfinished\n' > "$LEDGER"

log() { printf '[%(%F %T)T] %s: %s\n' -1 "$NODE" "$*"; }
record() {  # ASSET REVISION PATH T0
  local bytes; bytes=$(du -sbL "$3" | cut -f1)
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$bytes" "$(( $(date +%s) - $4 ))" "$(date -Is)" >> "$LEDGER"
}

# hf_repo TYPE REPO_ID [extra hf download args]
# Downloads the pinned revision into the hub cache and points refs/main at it, so upstream
# code that loads by name (offline at run time) resolves to the same revision.
hf_repo() {
  local type=$1 id=$2; shift 2
  local rev=${BCP_REV[$id]:?no pin for $id in env.sh} t0; t0=$(date +%s)
  log "$type $id @ ${rev:0:12}"
  "$HF" download "$id" --repo-type "$type" --revision "$rev" --max-workers 16 "$@" >/dev/null
  local dir="$HF_HUB_CACHE/${type}s--${id//\//--}"
  mkdir -p "$dir/refs" && printf '%s' "$rev" > "$dir/refs/main"
  record "$id" "$rev" "$dir/snapshots/$rev" "$t0"
}

index() {
  local id=Tevatron/browsecomp-plus-indexes; local rev=${BCP_REV[$id]} t0; t0=$(date +%s)
  log "index qwen3-embedding-8b @ ${rev:0:12} -> $BCP_INDEX_DIR"
  "$HF" download "$id" --repo-type dataset --revision "$rev" --include 'qwen3-embedding-8b/*' \
    --local-dir "$BCP_INDEX_DIR" --max-workers 16 >/dev/null
  record "$id:qwen3-embedding-8b" "$rev" "$BCP_INDEX_DIR/qwen3-embedding-8b" "$t0"
}

# warm_dataset REPO_ID SPLIT ROWS: download, then build the datasets Arrow cache the way upstream loads it
warm_dataset() {
  local id=$1 split=$2 rows=$3
  hf_repo dataset "$id"
  log "datasets cache $id[$split]"
  "$PY" - "$id" "$split" "${BCP_REV[$id]}" "$rows" <<'EOF'
import os, sys
from datasets import load_dataset
rid, split, rev, rows = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
ds = load_dataset(rid, split=split, revision=rev, cache_dir=os.environ["HF_DATASETS_CACHE"])
assert len(ds) == rows, f"{rid}[{split}] has {len(ds)} rows, expected {rows}"
print(f"  {rid}[{split}]: {len(ds)} rows")
EOF
}

decrypt() {
  local out="$BCP_DATA/browsecomp_plus_decrypted.jsonl"
  warm_dataset Tevatron/browsecomp-plus test 830
  if [[ -s $out && $(wc -l < "$out") -eq 830 ]]; then log "decrypted queries present"; return; fi
  log "decrypt queries -> $BCP_DATA (plaintext: stays on the cluster)"
  ( cd "$BCP_REPO" && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" scripts_build_index/decrypt_dataset.py \
      --output "$out" --generate-tsv "$BCP_DATA/queries.tsv" )
  chmod 600 "$out" "$BCP_DATA/queries.tsv"
  [[ $(wc -l < "$out") -eq 830 ]] || { echo "decrypted file does not have 830 lines" >&2; exit 1; }
}

roles=()
for r in "${@:-all}"; do [[ $r == all ]] && roles+=(answer judge) || roles+=("$r"); done
for role in "${roles[@]}"; do
  log "role: $role"
  case $role in
    smoke)  hf_repo model Qwen/Qwen3.5-0.8B ;;
    answer) hf_repo model Qwen/Qwen3.5-4B
            hf_repo model Qwen/Qwen3.5-9B
            hf_repo model Qwen/Qwen3-Embedding-8B
            hf_repo model Qwen/Qwen3-0.6B --include '*.json' --include '*.txt'   # tokenizer only
            index
            warm_dataset Tevatron/browsecomp-plus-corpus train 100195
            decrypt ;;
    judge)  hf_repo model Qwen/Qwen3-32B
            decrypt ;;
    *)      echo "unknown role: $role (smoke|answer|judge|all)" >&2; exit 2 ;;
  esac
done

cp "$LEDGER" "$MAS_RESULTS/staging/$NODE.tsv"
log "staged on $NODE:"; du -sh "$HF_HUB_CACHE"/* "$BCP_INDEX_DIR" "$BCP_DATA" 2>/dev/null; df -h /scratch | tail -1
