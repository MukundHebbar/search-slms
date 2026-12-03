#!/usr/bin/env bash
# Checks both uv envs on this node.
#   Without a GPU (verify.sbatch, CPU-only): versions, imports, flash-attn extension load, pyserini + JVM.
#   With a GPU (run again at the start of the preflight session): also CUDA kernels in both envs and a
#   vLLM smoke test of Qwen3.5-0.8B with the answering-server flags.
# Needs: install_envs.sh done; `stage_assets.sh smoke` on this node for the vLLM smoke test.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$MAS_SCRATCH/logs"
log() { printf '\n[%(%F %T)T] == %s\n' -1 "$*"; }
home_cache_before=$(du -sb "$HOME/.cache" 2>/dev/null | cut -f1)

GPU=0; nvidia-smi -L 2>/dev/null | grep -q '^GPU' && GPU=1
log "node $(hostname -s); GPU checks: $([[ $GPU == 1 ]] && echo on || echo 'off (no GPU allocated; rerun inside the preflight session)')"
[[ $GPU == 1 ]] && nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

log ".venv (locked): versions, flash-attn, faiss, retriever imports, JVM"
cd "$BCP_REPO"
"$BCP_VENV/bin/python" - "$GPU" <<'EOF'
import importlib.metadata as md, sys, torch
gpu = sys.argv[1] == "1"
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
for p in ("vllm", "transformers", "qwen-agent", "fastmcp", "datasets", "huggingface-hub", "pyserini", "flash-attn", "faiss-cpu"):
    print(f"  {p:16s} {md.version(p)}")
from flash_attn import flash_attn_func  # loads the CUDA extension (driver library, no GPU needed)
import faiss
if gpu:
    print("device", torch.cuda.get_device_name(0))
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    print("matmul ok", float((x @ x).float().abs().mean()))
    q = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16)
    flash_attn_func(q, q, q, causal=True); print("flash_attn kernel ok")
import searcher.searchers  # imports pyserini, which starts the JVM (needs Java 21)
print("retriever imports ok (pyserini + JVM)")
EOF

log ".venv-serve: versions$([[ $GPU == 1 ]] && echo ' + CUDA')"
"$BCP_SERVE_VENV/bin/python" - "$GPU" <<'EOF'
import importlib.metadata as md, sys, torch
print("vllm", md.version("vllm"), "| torch", torch.__version__, "| CUDA build", torch.version.cuda)
import vllm  # noqa: F401
if sys.argv[1] == "1":
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    print("capability", torch.cuda.get_device_capability(0), "| matmul ok", float((x @ x).float().abs().mean()))
EOF

vllm_smoke() {
  local snap vlog port=8100 vpid t0
  snap=$(bcp_snapshot Qwen/Qwen3.5-0.8B)
  [[ -d $snap ]] || { echo "Qwen3.5-0.8B not staged here: run stage_assets.sh smoke"; return 1; }
  vlog="$MAS_SCRATCH/logs/verify-vllm-${SLURM_JOB_ID:-manual}.log"
  "$BCP_SERVE_VENV/bin/vllm" serve "$snap" --served-model-name Qwen/Qwen3.5-0.8B \
    --host 127.0.0.1 --port $port --max-model-len 32768 --gpu-memory-utilization 0.5 \
    --reasoning-parser qwen3 --language-model-only --enable-prefix-caching > "$vlog" 2>&1 &
  vpid=$!
  trap 'kill '"$vpid"' 2>/dev/null || true' EXIT
  t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    kill -0 $vpid 2>/dev/null || { echo "vLLM exited during startup:"; tail -80 "$vlog"; return 1; }
    (( $(date +%s) - t0 > 900 )) && { echo "vLLM not healthy after 15 min"; tail -80 "$vlog"; return 1; }
    sleep 5
  done
  echo "server healthy after $(( $(date +%s) - t0 ))s (log: $vlog)"
  "$BCP_SERVE_VENV/bin/python" - "$port" <<'EOF'
import json, sys, urllib.request
body = {"model": "Qwen/Qwen3.5-0.8B", "max_tokens": 1024, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}],
        "chat_template_kwargs": {"enable_thinking": True}}
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=300))
m = r["choices"][0]["message"]
print("non-empty message fields:", sorted(k for k, v in m.items() if v))
print("reasoning_content chars:", len(m.get("reasoning_content") or ""), "| reasoning chars:", len(m.get("reasoning") or ""))
print("content:", repr((m.get("content") or "")[:200]), "| finish:", r["choices"][0]["finish_reason"])
print("usage:", r.get("usage"))
EOF
  grep -m 8 -i -E "KV cache|maximum concurrency|attention backend|cuda graph" "$vlog" || true
  kill $vpid 2>/dev/null || true; wait $vpid 2>/dev/null || true
}

if [[ $GPU == 1 ]]; then
  log "vLLM server smoke: Qwen3.5-0.8B with the answering-server flags"
  vllm_smoke
fi

home_cache_after=$(du -sb "$HOME/.cache" 2>/dev/null | cut -f1)
log "~/.cache grew by $(( (home_cache_after - home_cache_before) / 1048576 )) MiB (expected ~0: caches live on scratch)"
log "verify ok ($([[ $GPU == 1 ]] && echo 'CPU + GPU checks' || echo 'CPU checks; GPU checks pending'))"
