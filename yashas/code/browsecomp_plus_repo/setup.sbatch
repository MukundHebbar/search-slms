#!/bin/bash
#SBATCH -A priyesh.shukla
#SBATCH --qos=high
#SBATCH -p u22
#SBATCH --nodelist=node08
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -J bcp-setup
#SBATCH -o %x-%j.out
set -euxo pipefail
mkdir -p /scratch/$USER/browsecomp
cp ~/browsecomp/env.sh /scratch/$USER/browsecomp/env.sh
source /scratch/$USER/browsecomp/env.sh
cd $BCP_ROOT

# JDK 21 (pyserini / trec_eval), no sudo needed
if [ ! -x $JAVA_HOME/bin/java ]; then
  curl -sL -o jdk.tgz "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jdk/hotspot/normal/eclipse"
  mkdir -p jdk21 && tar xzf jdk.tgz -C jdk21 --strip-components=1 && rm jdk.tgz
fi
java -version

[ -d $BCP_REPO ] || git clone https://github.com/texttron/BrowseComp-Plus $BCP_REPO
cd $BCP_REPO
uv sync --python 3.10
source .venv/bin/activate
python -c "import vllm, torch, transformers, faiss; print(vllm.__version__, torch.__version__, transformers.__version__)"

mkdir -p data
python scripts_build_index/decrypt_dataset.py --output data/browsecomp_plus_decrypted.jsonl --generate-tsv topics-qrels/queries.tsv
wc -l data/browsecomp_plus_decrypted.jsonl topics-qrels/queries.tsv

huggingface-cli download Tevatron/browsecomp-plus-indexes --repo-type=dataset --include="qwen3-embedding-0.6b/*" --local-dir ./indexes
python -c "from datasets import load_dataset; ds=load_dataset('Tevatron/browsecomp-plus-corpus', split='train'); print(ds)"
for m in Qwen/Qwen3-4B Qwen/Qwen3-Embedding-0.6B Qwen/Qwen3-Reranker-0.6B Qwen/Qwen3-0.6B Qwen/Qwen3-32B; do
  huggingface-cli download $m --exclude "*.pth" "original/*" > /dev/null && echo "got $m"
done
du -sh $BCP_ROOT/* 
echo SETUP_DONE
