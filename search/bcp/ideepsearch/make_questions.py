#!/usr/bin/env python
"""Write the manifest's questions as a BrowseComp-Plus parquet subset: the input i-DeepSearch reads
(deploy_agent.py --data_path, decrypted by their utils/data_setup.load_bcplus_data). Rows are copied
unchanged (query and answer still encrypted), so their code sees exactly the upstream data.

  make_questions.py --dataset 'SNAPSHOT/data/test-*.parquet' --manifest M.json --out questions.parquet [--limit N]
"""
import argparse
import json

import duckdb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="glob of the BrowseComp-Plus test parquet files")
    ap.add_argument("--manifest", required=True, help="JSON with query_ids (tools/make_manifest.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N manifest ids only (smoke tests)")
    a = ap.parse_args()
    ids = [str(x) for x in json.load(open(a.manifest))["query_ids"]]
    if a.limit:
        ids = ids[:a.limit]
    con = duckdb.connect()
    con.execute("CREATE TEMP TABLE ids (qid VARCHAR, pos INTEGER)")
    con.executemany("INSERT INTO ids VALUES (?, ?)", [(q, i) for i, q in enumerate(ids)])
    con.execute(f"""CREATE TEMP TABLE subset AS
        SELECT d.* FROM read_parquet('{a.dataset}') d JOIN ids ON CAST(d.query_id AS VARCHAR) = ids.qid
        ORDER BY ids.pos""")
    got = [r[0] for r in con.execute("SELECT CAST(query_id AS VARCHAR) FROM subset").fetchall()]
    if sorted(got) != sorted(ids):
        raise SystemExit(f"subset has {len(got)} rows for {len(ids)} ids; missing {sorted(set(ids) - set(got))[:5]}")
    con.execute(f"COPY subset TO '{a.out}' (FORMAT parquet)")
    print(f"{len(got)} questions -> {a.out}")


if __name__ == "__main__":
    main()
