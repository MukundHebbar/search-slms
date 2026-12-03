#!/bin/bash
#SBATCH -J bcp-cpu
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH -c 2                # CPU-only (more than 2 cores bills a GPU on this cluster)
#SBATCH --mem=15000M
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Any CPU-only analysis step with the project environment loaded, from the upstream checkout.
#   cd ~/mas_slms && sbatch src/search/bcp/slurm/cpu.sbatch '$BCP_VENV/bin/python $BCP_HOME/tools/score.py run ...'
set -euo pipefail
source "$HOME/mas_slms/src/search/bcp/env.sh"
cd "$BCP_REPO"
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
echo "+ $1"
eval "$1"
echo "end=$(date -Is)"
