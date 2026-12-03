#!/bin/bash
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH -J dl-drtulu
#SBATCH -o %x-%j.out
export HF_HOME=/scratch/$USER/browsecomp/hf
T=$SECONDS
~/.venv/bin/hf download allenai/DR-Tulu2-4B > /dev/null 2>&1 || ~/.venv/bin/huggingface-cli download allenai/DR-Tulu2-4B > /dev/null
echo "DONE in $((SECONDS-T))s"; du -sh $HF_HOME/hub/models--allenai--DR-Tulu2-4B
