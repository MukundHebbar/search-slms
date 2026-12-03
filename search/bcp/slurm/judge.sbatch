#!/bin/bash
#SBATCH -J bcp-judge
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -C l40s
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --signal=B:TERM@120   # warn the script 2 min before the time limit
# Official judge (Qwen3-32B, TP 4, batch 64) for one model's run, usually on the node that answered.
#   cd ~/mas_slms && sbatch -d afterany:ANSWER_JOB -w node07 src/search/bcp/slurm/judge.sbatch RUN_ID qwen3.5-4b
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID args=$* start=$(date -Is)"
# exec: Slurm signals reach the script that owns the cleanup trap (a wrapper shell would die first).
# source, not run: bash reads a sourced file whole before running it but reads a script as it goes, so a code
# push (rsync replaces the file on NFS) killed a running job with "Stale file handle" (2026-12-03).
exec bash -c 'source "$0" "$@"' "$HOME/mas_slms/src/search/bcp/runner/judge.sh" "$@"
