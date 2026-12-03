#!/bin/bash
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node07
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -J embed-audit
#SBATCH -o %x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=/scratch/mukund.hebbar/mas_slms
cd ~/browsecomp/analysis
~/.venv/bin/python embed_audit.py traces_r11.jsonl "$M/indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
  $(ls -d $M/hf/hub/models--Qwen--Qwen3-Embedding-8B/snapshots/*/ | head -1) embed_audit_r11.json
