import argparse, csv, sys, time
sys.path.insert(0, "searcher")
from searchers import SearcherType

cls = SearcherType.get_searcher_class("faiss-rerank")
p = argparse.ArgumentParser(); cls.parse_args(p)
args = p.parse_args(["--index-path", "indexes/qwen3-embedding-0.6b/corpus.shard*.pkl",
                     "--model-name", "Qwen/Qwen3-Embedding-0.6B", "--normalize", "--attn-implementation", "sdpa"])
t = time.time(); s = cls(args); print(f"load {time.time()-t:.0f}s, {len(s.lookup)} docs indexed")

qrels = {}
for line in open("topics-qrels/qrel_evidence.txt"):
    qid, _, docid, rel = line.split()
    qrels.setdefault(qid, set()).add(docid)
queries = list(csv.reader(open("topics-qrels/queries.tsv"), delimiter="\t"))[:5]
for qid, q in queries:
    base = [r["docid"] for r in super(type(s), s).search(q, 5)]
    t = time.time(); rr = s.search(q, 5); dt = time.time() - t
    ev = qrels.get(qid, set())
    print(f"q{qid}: rerank {dt:.2f}s | evidence in top5 base={len(ev & set(base))} rerank={len(ev & {r['docid'] for r in rr})} | "
          f"scores {[round(r['score'], 3) for r in rr]}")
