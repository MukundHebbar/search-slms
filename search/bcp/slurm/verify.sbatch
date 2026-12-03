#!/bin/bash
#SBATCH -J bcp-verify
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH -c 2                # CPU-only: no GPUs for setup work
#SBATCH --mem=15000M
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# CPU-only checks of both envs (imports, flash-attn extension, pyserini + JVM), plus the smoke model download.
# CUDA and vLLM checks run later with `verify_envs.sh` inside the preflight GPU session.
#   cd ~/mas_slms && sbatch -w node07 src/search/bcp/slurm/verify.sbatch
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
bash "$HOME/mas_slms/src/search/bcp/setup/stage_assets.sh" smoke
bash "$HOME/mas_slms/src/search/bcp/setup/verify_envs.sh"
echo "end=$(date -Is)"
