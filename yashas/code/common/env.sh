# Source this on node08 to get the BrowseComp-Plus environment.
export BCP_ROOT=/scratch/$USER/browsecomp
export BCP_REPO=$BCP_ROOT/BrowseComp-Plus
export HF_HOME=$BCP_ROOT/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export UV_CACHE_DIR=$BCP_ROOT/uv-cache
export UV_PYTHON_INSTALL_DIR=$BCP_ROOT/uv-python
export JAVA_HOME=$BCP_ROOT/jdk21
export PATH=$JAVA_HOME/bin:$HOME/.local/bin:$PATH
export TMPDIR=$BCP_ROOT/tmp
mkdir -p $TMPDIR
if [ -f $BCP_REPO/.venv/bin/activate ]; then source $BCP_REPO/.venv/bin/activate; fi
