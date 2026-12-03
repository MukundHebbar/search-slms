#!/usr/bin/env python
"""Sample the BrowseComp-Plus evaluation subset: uniform N of the 830 test questions.

Spec (BROWSECOMP_PLUS_TIMING_PLAN.md, "Question sourcing"):
  ids = sorted distinct query_id strings; sample = random.Random(seed).sample(ids, n)
Writes
  --manifest-out  ids in sample order, seed, dataset revision, Python version (no question text)
  --tsv-out       headerless "query_id<TAB>query" rows in sample order, copied from the upstream
                  queries.tsv (plaintext: keep on the cluster)
Idempotent: if the manifest already exists, the sample must match it exactly.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import tempfile
from pathlib import Path


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decrypted", required=True, help="upstream decrypted JSONL (query_id, query, answer)")
    ap.add_argument("--queries-tsv", required=True, help="upstream queries.tsv from decrypt_dataset.py")
    ap.add_argument("--dataset-revision", required=True)
    ap.add_argument("--manifest-out", required=True)
    ap.add_argument("--tsv-out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    answers = {}
    with open(args.decrypted, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            answers[str(rec["query_id"])] = rec.get("answer")
    assert len(answers) == 830, f"expected 830 distinct query_ids, found {len(answers)}"

    with open(args.queries_tsv, encoding="utf-8", newline="") as f:
        rows = {r[0].strip(): r[1].strip() for r in csv.reader(f, delimiter="\t")}
    assert set(rows) == set(answers), "queries.tsv and the decrypted JSONL disagree on query_ids"

    ids = sorted(answers)  # string sort, as the spec says
    sample = random.Random(args.seed).sample(ids, args.n)
    assert len(set(sample)) == args.n
    missing = [q for q in sample if not answers[q] or not rows[q]]
    assert not missing, f"sampled ids without question or answer: {missing}"

    lines = []
    for q in sample:
        buf = []
        w = csv.writer(_ListWriter(buf), delimiter="\t", lineterminator="\n")
        w.writerow([q, rows[q]])
        lines.append("".join(buf))
    tsv = "".join(lines)

    manifest = {
        "label": f"BrowseComp-Plus test, uniform {args.n}-question subset, seed {args.seed}",
        "dataset": "Tevatron/browsecomp-plus",
        "split": "test",
        "dataset_revision": args.dataset_revision,
        "n_total": len(ids),
        "n": args.n,
        "seed": args.seed,
        "sampler": "random.Random(seed).sample(sorted(str query_ids), n)",
        "python": platform.python_version(),
        "tsv_sha256": hashlib.sha256(tsv.encode()).hexdigest(),
        "query_ids": sample,
    }

    mpath, tpath = Path(args.manifest_out), Path(args.tsv_out)
    if mpath.exists():
        old = json.loads(mpath.read_text())
        assert old["query_ids"] == sample and old["dataset_revision"] == args.dataset_revision, \
            f"existing manifest {mpath} differs from this sample"
    else:
        atomic_write(mpath, json.dumps(manifest, indent=2) + "\n")
    if not tpath.exists() or hashlib.sha256(tpath.read_bytes()).hexdigest() != manifest["tsv_sha256"]:
        atomic_write(tpath, tsv)
        os.chmod(tpath, 0o600)
    print(f"manifest ok: {args.n} ids, seed {args.seed}, first {sample[:5]} -> {mpath}, {tpath}")


class _ListWriter:
    def __init__(self, buf):
        self.buf = buf

    def write(self, s):
        self.buf.append(s)


if __name__ == "__main__":
    main()
