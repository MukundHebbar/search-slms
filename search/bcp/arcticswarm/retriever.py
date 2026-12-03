#!/usr/bin/env python
"""HTTP retrieval service behind ArcticSwarm's `local` corpus backend (arcticswarm/patches/0001-*.patch): the
standard BrowseComp-Plus retriever, Qwen3-Embedding-8B over the upstream FAISS index, through upstream's own
FaissSearcher (searcher/searchers/faiss_searcher.py of the pinned BrowseComp-Plus checkout, used as a library,
unmodified, with upstream's argument defaults). Same encoder, query prefix, index and ranking as our r10/r11 runs.

Endpoints (JSON; the result shape of arcticswarm/tools/corpus_retriever.py):
  POST /search {"query", "count"}  top-`count` documents. description = upstream's search snippet (first 512
                                   tokens of the document, Qwen3-0.6B tokenizer, searcher/tools.py logic);
                                   url = corpus://bcp/<docid> (ArcticSwarm does not show it to the model).
  POST /fetch  {"query", "count"}  top-`count` documents in full: ArcticSwarm's web_fetch takes a query, as with
                                   the Cortex full-document service in the paper; their tool caps what it shows.
  GET  /                           health
Every request is appended to --log (JSONL: time, endpoint, query, count, docids, scores, latency); convert.py
recovers each question's retrieved documents from it.

  retriever.py --index-path 'DIR/corpus.shard*.pkl' --model-name SNAPSHOT --snippet-tokenizer SNAPSHOT \
               --port 8090 --log retrieval.jsonl
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

MAX_COUNT = 100   # ArcticSwarm's web_search caps count at 100 (web_fetch at 10)


class Retriever:
    def __init__(self, a):
        sys.path.insert(0, str(Path(os.environ["BCP_REPO"]) / "searcher"))
        from searchers.faiss_searcher import FaissSearcher
        p = argparse.ArgumentParser()
        FaissSearcher.parse_args(p)   # upstream defaults: eos pooling, float16, corpus dataset, task prefix, 8192
        self.args = p.parse_args(["--index-path", a.index_path, "--model-name", a.model_name, "--normalize"])
        self.searcher = FaissSearcher(self.args)
        self.lock = threading.Lock()  # one GPU encoder and one FAISS index: serve searches one at a time
        self.n = a.snippet_max_tokens
        # Upstream (searcher/tools.py): ids = tokenizer.encode(text); if len(ids) > n: decode(ids[:n]).
        # The Rust tokenizer truncates to n + 1 ids (the same first ids, GIL released); decoding uses the
        # same AutoTokenizer upstream uses.
        self.hf_tok = AutoTokenizer.from_pretrained(a.snippet_tokenizer)
        self.rust_tok = Tokenizer.from_file(str(Path(a.snippet_tokenizer) / "tokenizer.json"))
        self.rust_tok.no_padding()
        self.rust_tok.enable_truncation(max_length=self.n + 1)
        self.snippets: dict[str, str] = {}

    def snippet(self, docid: str, text: str) -> str:
        s = self.snippets.get(docid)
        if s is None:
            ids = self.rust_tok.encode_batch([text], add_special_tokens=False)[0].ids
            s = self.hf_tok.decode(ids[:self.n], skip_special_tokens=True) if len(ids) > self.n else text
            self.snippets[docid] = s
        return s

    def search(self, query: str, count: int) -> list[dict]:
        with self.lock:
            return self.searcher.search(query, count)


def make_handler(r: Retriever, log_path: Path):
    log_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # requests are logged as JSONL instead
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "docs": len(r.searcher.docid_to_text)})

        def do_POST(self):
            t0 = time.time()
            endpoint = self.path.strip("/")
            if endpoint not in ("search", "fetch"):
                return self._send(404, {"error": f"unknown endpoint {self.path}"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                query = str(req.get("query") or "").strip()
                count = max(1, min(int(req.get("count") or 1), MAX_COUNT))
                if not query:
                    return self._send(400, {"error": "empty query"})
                hits = r.search(query, count)
                if endpoint == "search":
                    results = [{"title": "", "url": f"corpus://bcp/{h['docid']}",
                                "description": r.snippet(str(h["docid"]), h["text"]),
                                "cosine_similarity": h["score"], "reranker_score": 0.0, "text_match": 0.0}
                               for h in hits]
                else:
                    results = [{"text": h["text"], "cosine_similarity": h["score"], "reranker_score": 0.0}
                               for h in hits]
            except Exception as exc:  # report, keep serving
                return self._send(500, {"error": repr(exc)})
            self._send(200, {"results": results})
            rec = {"t": t0, "endpoint": endpoint, "query": query, "count": count,
                   "docids": [str(h["docid"]) for h in hits], "scores": [round(h["score"], 5) for h in hits],
                   "latency_s": round(time.time() - t0, 4)}
            with log_lock, open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index-path", required=True, help="glob of the upstream qwen3-embedding-8b index shards")
    ap.add_argument("--model-name", required=True, help="Qwen3-Embedding-8B snapshot directory")
    ap.add_argument("--snippet-tokenizer", required=True, help="Qwen3-0.6B snapshot directory (upstream's snippet tokenizer)")
    ap.add_argument("--snippet-max-tokens", type=int, default=512)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    t = time.time()
    r = Retriever(a)
    print(f"retriever ready in {time.time() - t:.0f}s: {len(r.searcher.docid_to_text)} documents, "
          f"index {r.args.index_path}, snippets {r.n} tokens", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(r, Path(a.log)))
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
