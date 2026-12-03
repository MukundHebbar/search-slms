#!/usr/bin/env python
"""Write a slice of the manifest's questions as ArcticSwarm's eval CSV (their unified_eval format), with their
own writer (arcticswarm.eval.data.external.utils.write_unified_eval_csv), so their loader parses it like the
browsecomp_plus_v1.csv their scripts/fetch_datasets.sh builds: dataset BROWSECOMP_PLUS_V1 (their official
BrowseComp-Plus judge path), eval_mode QA, is_vip true. CONV_ID is bcp_<query_id>.

The question text is the upstream decrypted `query` (what every other run here sends). The file holds plaintext
questions and answers: write it under $MAS_DATA (cluster only, never synced), mode 600.

  make_questions.py --decrypted DECRYPTED.jsonl --manifest M.json --out Q.csv [--offset N] [--limit N]
"""
import argparse
import json
import os
from pathlib import Path

from arcticswarm.eval.data.external.utils import write_unified_eval_csv

DATASET = "BROWSECOMP_PLUS_V1"


def conv_id(qid: str) -> str:
    return f"bcp_{qid}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decrypted", required=True, help="upstream decrypted JSONL (query_id, query, answer)")
    ap.add_argument("--manifest", required=True, help="JSON with query_ids (tools/make_manifest.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N manifest ids")
    ap.add_argument("--limit", type=int, default=0, help="then keep N ids (0 = all)")
    a = ap.parse_args()
    ids = [str(x) for x in json.load(open(a.manifest))["query_ids"]]
    ids = ids[a.offset:]
    if a.limit:
        ids = ids[:a.limit]
    want, recs = set(ids), {}
    with open(a.decrypted, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if str(r["query_id"]) in want:
                recs[str(r["query_id"])] = r
    missing = [q for q in ids if q not in recs]
    if missing:
        raise SystemExit(f"{len(missing)} manifest ids not in {a.decrypted}: {missing[:5]}")
    examples = [{"id": conv_id(q), "question": recs[q]["query"], "expected_answer": recs[q]["answer"]} for q in ids]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_unified_eval_csv(examples, out, dataset_name=DATASET, eval_mode="QA")
    os.chmod(out, 0o600)
    print(f"{len(examples)} questions (manifest positions {a.offset}..{a.offset + len(examples) - 1}) -> {out}")


if __name__ == "__main__":
    main()
