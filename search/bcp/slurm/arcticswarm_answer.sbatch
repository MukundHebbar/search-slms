#!/bin/bash
#SBATCH -J as-answer
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=240G
#SBATCH -C l40s
#SBATCH -t 13:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --signal=B:TERM@120   # warn the script 2 min before the time limit
# One ArcticSwarm condition for Qwen3.5-9B: retrieval on GPU 0, vLLM servers on GPUs 1-3, their eval CLI.
# Needs setup.sbatch install_arcticswarm.sh on the same node first. -t is the hard ceiling (13 h, the swarm
# limit); pass a shorter one for the single agent (sbatch -t 04:00:00 ...).
#   cd ~/mas_slms && sbatch -w node08 src/search/bcp/slurm/arcticswarm_answer.sbatch MODE RUN_ID COND [OFFSET [LIMIT]] [-- K=V ...]
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID args=$* start=$(date -Is)"
# exec: Slurm signals reach the script that owns the cleanup trap (a wrapper shell would die first).
# source, not run: bash reads a sourced file whole before running it but reads a script as it goes, so a code
# push (rsync replaces the file on NFS) killed a running job with "Stale file handle" (2026-12-03).
exec bash -c 'source "$0" "$@"' "$HOME/mas_slms/src/search/bcp/arcticswarm/answer.sh" "$@"
