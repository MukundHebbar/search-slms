#!/bin/bash
#SBATCH -J bcp-preflight-mock
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH -c 2                # CPU-only: mock LLM and retriever, no models
#SBATCH --mem=15000M
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Runner preflight against a scripted mock backend (tools/preflight_mock.sh).
#   cd ~/mas_slms && sbatch src/search/bcp/slurm/preflight_mock.sbatch preflight_mock_YYYYMMDD
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID args=$* start=$(date -Is)"
bash "$HOME/mas_slms/src/search/bcp/tools/preflight_mock.sh" "$@"
echo "end=$(date -Is)"
