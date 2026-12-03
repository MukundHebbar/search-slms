#!/usr/bin/env python
"""Upstream BrowseComp-Plus retriever MCP server with three throughput fixes. Search results are unchanged.

Runs searcher/mcp_server.py unmodified, with the same arguments. Measured on 2026-11-30 with 100
concurrent trajectories, the stock server made each search wait 9-11 s (median) although one search
takes about 0.2 s alone, which left the vLLM servers mostly idle. There were two serialisation points:

1. FastMCP 2.9.2 runs synchronous tools inline on its event loop, so searches ran one at a time.
   Fix: FastMCP's own FunctionTool.run (unchanged) executes in a bounded worker-thread pool
   (BCP_TOOL_THREADS, default 8), so encoding and snippet tokenisation for different requests overlap.
2. faiss-cpu IndexFlatIP.search for one query takes about 105 ms and holds the GIL (measured: two
   threads give a 1.16x speedup), so searches stayed serialised.
   Fix: tevatron's FaissFlatSearcher.search computes the same exact inner-product top-k over the same
   fp32 vectors on the retriever's GPU (TF32 off), which takes about 1 ms. FAISS still builds the
   index; the vectors are copied from it once.
3. Snippets: upstream tokenises each whole returned document (p95 80K chars, max 676K) to keep its
   first 512 tokens. That costs about 50 ms per search, mostly holding the GIL (measured: two threads
   give a 1.31x speedup). Fix: the same Rust tokenizer truncates to snippet_max_tokens + 1 ids inside
   encode_batch, which releases the GIL. The upstream logic is unchanged: it still checks
   "len > 512", slices, and decodes with the original tokenizer. A self-test at startup compares
   snippets from both paths on the longest and some random corpus documents (default 3 + 300;
   200 + 300 passed once), and the server refuses to start on any difference.

tools/check_retrieval.py replays queries recorded from the stock server before every measured run
and aborts the run unless at least 98% return identical top-k document IDs in the same order.
"""
import random
import time
import asyncio
import inspect
import os
import runpy
import sys
import threading
from pathlib import Path

import anyio
import numpy as np
import torch
from fastmcp.tools.tool import FunctionTool
from tevatron.retriever.searcher import FaissFlatSearcher
from tokenizers import Tokenizer

# ---- 1. concurrent tool execution
_orig_run = FunctionTool.run
_limiter = None


async def _threaded_run(self, arguments):
    global _limiter
    if inspect.iscoroutinefunction(self.fn):
        return await _orig_run(self, arguments)
    if _limiter is None:  # must be created inside the running event loop
        _limiter = anyio.CapacityLimiter(int(os.environ.get("BCP_TOOL_THREADS", "8")))
    return await anyio.to_thread.run_sync(asyncio.run, _orig_run(self, arguments), limiter=_limiter)


FunctionTool.run = _threaded_run

# ---- 2. exact inner-product top-k on the GPU (same vectors and metric as IndexFlatIP)
torch.backends.cuda.matmul.allow_tf32 = False
_xb_lock = threading.Lock()


def _gpu_search(self, q_reps: np.ndarray, k: int):
    xb = getattr(self, "_xb_gpu", None)
    if xb is None:
        with _xb_lock:
            xb = getattr(self, "_xb_gpu", None)
            if xb is None:
                xb = torch.from_numpy(self.index.reconstruct_n(0, self.index.ntotal)).to("cuda")
                self._xb_gpu = xb
                print(f"GPU inner-product search over {tuple(xb.shape)} float32 vectors", flush=True)
    q = torch.from_numpy(np.ascontiguousarray(q_reps, dtype=np.float32)).to("cuda")
    scores, idx = torch.topk(q @ xb.T, k, dim=1)
    return scores.cpu().numpy(), idx.cpu().numpy()


FaissFlatSearcher.search = _gpu_search

# ---- 3. snippet tokenisation: truncate in Rust (GIL released), same snippets as upstream
script = Path(os.environ["BCP_REPO"]) / "searcher" / "mcp_server.py"
sys.path.insert(0, str(script.parent))
import tools as upstream_tools  # noqa: E402  searcher/tools.py, the module mcp_server.py imports
from searchers.faiss_searcher import FaissSearcher  # noqa: E402

argv = sys.argv[1:]
SNIPPET_MAX = int(argv[argv.index("--snippet-max-tokens") + 1]) if "--snippet-max-tokens" in argv else 512
_DOCS = {}
_orig_load_dataset = FaissSearcher._load_dataset


def _load_dataset(self):
    _orig_load_dataset(self)
    _DOCS["map"] = self.docid_to_text


FaissSearcher._load_dataset = _load_dataset


class _SnippetTokenizer:
    """encode() returns the first SNIPPET_MAX + 1 ids of tokenizer.encode(text), truncated in Rust."""

    def __init__(self, hf_tok):
        self.hf = hf_tok
        self.rust = Tokenizer.from_str(hf_tok._tokenizer.to_str())  # private copy: truncation set once
        self.rust.no_padding()
        self.rust.enable_truncation(max_length=SNIPPET_MAX + 1)

    def encode(self, text, add_special_tokens=False):
        return self.rust.encode_batch([text], add_special_tokens=add_special_tokens)[0].ids

    def decode(self, ids, **kw):
        return self.hf.decode(ids, **kw)


def _snippet(tok, text):  # upstream searcher/tools.py logic, verbatim apart from the tokenizer object
    tokens = tok.encode(text, add_special_tokens=False)
    if len(tokens) > SNIPPET_MAX:
        return tok.decode(tokens[:SNIPPET_MAX], skip_special_tokens=True)
    return text


def _self_test(hf_tok, fast_tok):
    docs = _DOCS.get("map")
    if not docs:
        raise RuntimeError("snippet self-test: corpus not loaded")
    # Full 200 longest + 300 random passed on 2026-11-30 (r4, 500/500, about 630 s: the longest documents
    # reach 10M chars). Later runs re-check a smaller sample; BCP_SNIPPET_SELFTEST="longest,random".
    n_long, n_rand = (int(x) for x in os.environ.get("BCP_SNIPPET_SELFTEST", "3,300").split(","))
    by_len = sorted(docs, key=lambda d: -len(docs[d]))
    sample = by_len[:n_long] + random.Random(0).sample(by_len[n_long:], n_rand)
    t = time.time()
    bad = [d for d in sample if _snippet(hf_tok, docs[d]) != _snippet(fast_tok, docs[d])]
    print(f"snippet self-test: {len(sample) - len(bad)}/{len(sample)} identical "
          f"(longest doc {len(docs[by_len[0]])} chars) in {time.time() - t:.0f}s", flush=True)
    if bad:
        raise RuntimeError(f"snippet self-test failed for docids {bad[:10]}")


class _AutoTokenizerShim:
    @staticmethod
    def from_pretrained(name, *a, **k):
        hf_tok = upstream_tools.AutoTokenizer_orig.from_pretrained(name, *a, **k)
        fast = _SnippetTokenizer(hf_tok)
        _self_test(hf_tok, fast)
        return fast


upstream_tools.AutoTokenizer_orig = upstream_tools.AutoTokenizer
upstream_tools.AutoTokenizer = _AutoTokenizerShim

sys.argv = [str(script), *argv]
print(f"retriever launcher: tool threads = {os.environ.get('BCP_TOOL_THREADS', '8')}, GPU inner-product search, "
      f"Rust-truncated snippets ({SNIPPET_MAX} tokens)", flush=True)
runpy.run_path(str(script), run_name="__main__")
