#!/bin/bash
#SBATCH -J bcp-setup
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH -c 2                # CPU-only jobs with more than 2 cores get a billed GPU added
#SBATCH --mem=15000M        # stays under 2 x MaxMemPerCPU (8000M), so no extra CPUs are added
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out   # relative to the submit directory: submit from ~/mas_slms
# Runs one setup script from setup/ (default install_envs.sh: both BrowseComp-Plus uv environments, in home).
# CPU-only, so it neither bills GPUs nor uses the account's GPU cap.
#   cd ~/mas_slms && sbatch -w node07 src/search/bcp/slurm/setup.sbatch [install_ideepsearch.sh]
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
bash "$HOME/mas_slms/src/search/bcp/setup/${1:-install_envs.sh}"
echo "end=$(date -Is)"
