#!/usr/bin/env python
"""Stand-in for the BrowseComp-Plus MCP retriever in the CPU-only runner preflight.

Same server name, tool name, description, argument, transport and path as searcher/mcp_server.py
(search only, as without --get-document), and the same result shape: 5 hits of {docid, score, snippet}
at about the real size (~11K characters per search, ~2.9K tokens). Each snippet starts with
`ECHO <query>` so the mock LLM can check that a result reached the conversation that asked for it.
A query containing RAISE raises; one containing HANG never returns.
"""
import argparse
import asyncio
import hashlib
from typing import Any, Dict, List

from fastmcp import FastMCP

FILLER = ("The archive record describes a regional figure, an institution and a sequence of dated events, "
          "with names, places and numbers that a researcher would cross-check against other sources. ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    mcp = FastMCP(name="search-server")

    @mcp.tool(name="search", description="Perform a search on a knowledge source. Returns top-5 hits with docid, "
              "score, and snippet. The snippet contains the document's contents (may be truncated based on token limits).")
    async def search(query: str) -> List[Dict[str, Any]]:
        if "RAISE" in query:
            raise RuntimeError("mock retriever failure")
        if "HANG" in query:
            await asyncio.sleep(10 ** 6)
        h = int(hashlib.sha1(query.encode()).hexdigest(), 16)
        tag = query.split(" qid=", 1)[-1]
        return [{"docid": str((h >> (8 * i)) % 100000), "score": 0.9 - 0.1 * i,
                 "snippet": f"ECHO qid={tag} " + FILLER * 11} for i in range(5)]

    mcp.run(transport="sse", path="/mcp", port=args.port)


if __name__ == "__main__":
    main()
