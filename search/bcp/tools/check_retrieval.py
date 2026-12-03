#!/usr/bin/env python
"""Check that a retriever server returns the same ranked document IDs as the stock server.

Replays queries recorded in a reference tools.jsonl (written by run_answers.py against the stock
upstream server). The first few run one at a time (this also warms up the tokenizers), then all of
them run concurrently. Compares top-k docid lists in order. Writes a JSON report with match rates
and latency, and exits 1 if the exact-order match rate is below --min-exact.
"""
import argparse
import asyncio
import json
import re
import sys
import time

from fastmcp import Client
from fastmcp.client.transports import SSETransport

DOCID = re.compile(r'"docid"\s*:\s*"?([^",}\s]+)')


def load_reference(path, n):
    seen, out = set(), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("error") or r.get("tool_error_text") or not r.get("docids"):
                continue
            try:
                q = json.loads(r["args"])["query"]
            except Exception:  # noqa: BLE001
                continue
            if q in seen:
                continue
            seen.add(q)
            out.append((q, r["docids"]))
            if len(out) >= n:
                break
    return out


async def search(client, q):
    t = time.time()
    res = await client.call_tool("search", {"query": q})
    items = getattr(res, "content", res)
    text = "\n".join(getattr(c, "text", "") or "" for c in items)
    return DOCID.findall(text), time.time() - t


async def run(args):
    ref = load_reference(args.reference, args.n)
    async with Client(SSETransport(args.url)) as client:
        warm = [await search(client, q) for q, _ in ref[:3]]
        sem = asyncio.Semaphore(args.concurrency)

        async def guarded(q):
            async with sem:
                return await search(client, q)

        t0 = time.time()
        got = await asyncio.gather(*(guarded(q) for q, _ in ref))
        wall = time.time() - t0
    exact = sum(1 for (_, want), (have, _) in zip(ref, got) if have == want)
    same_set = sum(1 for (_, want), (have, _) in zip(ref, got) if set(have) == set(want))
    lat = sorted(s for _, s in got)
    report = {
        "reference": args.reference, "queries": len(ref), "concurrency": args.concurrency,
        "exact_order_match": exact, "same_set_match": same_set,
        "exact_rate": exact / len(ref) if ref else None,
        "warmup_latency_s": [round(s, 3) for _, s in warm],
        "concurrent_wall_s": round(wall, 2), "searches_per_s": round(len(ref) / wall, 1) if wall else None,
        "latency_p50_s": round(lat[len(lat) // 2], 3) if lat else None,
        "latency_p95_s": round(lat[int(len(lat) * 0.95)], 3) if lat else None,
        "mismatches": [{"query": q, "want": want, "have": have}
                       for (q, want), (have, _) in zip(ref, got) if have != want][:20],
    }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080/mcp")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--min-exact", type=float, default=0.98)
    args = ap.parse_args()
    report = asyncio.run(run(args))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    brief = {k: report[k] for k in ("queries", "exact_order_match", "same_set_match", "searches_per_s",
                                    "latency_p50_s", "latency_p95_s")}
    print("RETRIEVAL_CHECK", json.dumps(brief), flush=True)
    sys.exit(0 if (report["exact_rate"] or 0) >= args.min_exact else 1)


if __name__ == "__main__":
    main()
