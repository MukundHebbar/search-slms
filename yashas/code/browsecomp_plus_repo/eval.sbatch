#!/bin/bash
# Judge both subset runs with Qwen3-32B (the benchmark's default judge), read from
# mukund.hebbar's node08 scratch copy (shared with us).
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH -J bcp-eval
#SBATCH -o %x-%j.out
set -euo pipefail
source /scratch/$USER/browsecomp/env.sh
cd $BCP_REPO
TAG=sub${N:-30}
JUDGE=$(ls -d /scratch/mukund.hebbar/mas_slms/hf/hub/models--Qwen--Qwen3-32B/snapshots/*/ | head -1)
T0=$SECONDS
for run in runs/$TAG/*/qwen3-4b; do
  python scripts_evaluation/evaluate_run.py --input_dir $run --model $JUDGE --tensor_parallel_size 2 --eval_dir evals/$TAG/judge-qwen3-32b/$(basename $(dirname $run))
  echo "judged $run at $((SECONDS-T0))s"
done
grep -h -E '"(Accuracy|Recall|Calibration Error) \(%\)"|"search"' evals/$TAG/judge-qwen3-32b/*/*summary*.json || find evals/$TAG -name "*.json" | head
