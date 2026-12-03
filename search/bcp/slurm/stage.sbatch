#!/bin/bash
#SBATCH -J bcp-stage
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH -c 2                # CPU-only: no GPU billing (downloads are network-bound)
#SBATCH --mem=15000M
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Downloads pinned assets to the scratch of the node it runs on. Pin the node with -w.
#   cd ~/mas_slms && sbatch -w node07 src/search/bcp/slurm/stage.sbatch all
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID roles=${*:-all} start=$(date -Is)"
bash "$HOME/mas_slms/src/search/bcp/setup/stage_assets.sh" "${@:-all}"
echo "end=$(date -Is)"
