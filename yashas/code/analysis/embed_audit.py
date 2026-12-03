"""Embedding-space audit of the 9B traces with the official Qwen3-Embedding-8B index.

For every question: (1) how close each agent query came to an evidence/gold doc (rank in the full
corpus), (2) how a query made of one clue copied from the question compares, (3) whether the
evidence docs form a connected cluster in the doc-doc nearest-neighbour graph, and whether the
docs the agent actually saw were within reach of that cluster.

usage: python embed_audit.py TRACES_JSONL INDEX_GLOB MODEL_PATH OUT_JSON
"""
import glob
import json
import pickle
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

traces_path, index_glob, model_path, out_path = sys.argv[1:5]
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
dev = "cuda"

# ---- index --------------------------------------------------------------------------------
reps, lookup = [], []
for f in sorted(glob.glob(index_glob)):
    r, l = pickle.load(open(f, "rb"))
    reps.append(np.asarray(r, dtype=np.float32))
    lookup += [str(x) for x in l]
D = torch.from_numpy(np.concatenate(reps)).to(dev, torch.float16)
D = F.normalize(D.float(), dim=-1).half()
pos = {d: i for i, d in enumerate(lookup)}
print("index", D.shape, flush=True)

# ---- query encoder (last-token pooling, left padding, normalized) ---------------------------
tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(dev).eval()


@torch.no_grad()
def embed(texts, add_eos, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        batch = [PREFIX + t + (tok.eos_token if add_eos else "") for t in texts[i:i + bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        h = model(**enc).last_hidden_state[:, -1]
        out.append(F.normalize(h.float(), dim=-1).half())
    return torch.cat(out)


T = [json.loads(l) for l in open(traces_path)]

# ---- validation: reproduce logged top-5 for a sample of agent queries -----------------------
sample = [(s["args"]["query"], [h["docid"] for h in s["hits"]]) for t in T[:40] for s in t["steps"]
          if s["tool"] == "search" and s.get("hits") and isinstance(s["args"].get("query"), str)][:60]
best_mode, best_match = None, -1
for add_eos in (False, True):
    E = embed([q for q, _ in sample], add_eos)
    top = (E @ D.T).topk(5, dim=1).indices.cpu().tolist()
    match = sum(set(lookup[j] for j in row) == set(ref) for row, (_, ref) in zip(top, sample))
    print(f"validation add_eos={add_eos}: top-5 set match {match}/{len(sample)}", flush=True)
    if match > best_match:
        best_mode, best_match = add_eos, match
ADD_EOS = best_mode


def ranks_of(qvecs, targets_idx):
    """rank (1-based) of the best-ranked target doc for each query vector"""
    S = qvecs @ D.T  # [q, N]
    out = []
    for row, tgt in zip(S, targets_idx):
        if not tgt:
            out.append(None)
            continue
        best = row[tgt].max()
        out.append(int((row > best).sum().item()) + 1)
    return out


def clues(question):
    parts = re.split(r"(?<=[.?!;])\s+|\n+|\s(?=[A-Z]\.\s)|\s(?=\d\)\s)", question)
    return [p.strip() for p in parts if len(p.split()) >= 5]


result = {"validation_match": best_match, "validation_n": len(sample), "add_eos": ADD_EOS, "questions": []}
for t in T:
    tgt = [pos[d] for d in set(t["evidence"]) | set(t["gold"]) if d in pos]
    gold_idx = [pos[d] for d in t["gold"] if d in pos]
    queries = [s["args"]["query"] for s in t["steps"] if s["tool"] == "search" and isinstance(s["args"].get("query"), str)]
    cl = clues(t["question"])
    texts = queries + cl + [t["question"]]
    V = embed(texts, ADD_EOS) if texts else None
    r_any = ranks_of(V, [tgt] * len(texts)) if texts else []
    r_gold = ranks_of(V, [gold_idx] * len(texts)) if texts else []
    nq, nc = len(queries), len(cl)

    # evidence cluster: doc-doc neighbour ranks among this question's evidence+gold docs
    cluster = {}
    if len(tgt) >= 2:
        Ev = D[tgt]
        S = Ev @ D.T  # [m, N]
        m = len(tgt)
        R = torch.zeros(m, m, dtype=torch.long)
        for a in range(m):
            order = torch.argsort(S[a], descending=True)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(1, order.numel() + 1, device=order.device)
            for b in range(m):
                R[a, b] = rank[tgt[b]] - 1  # self is rank 1 -> neighbours start at 1
        for k in (10, 50, 200):
            adj = (R <= k) | (R.T <= k)
            seenc, stack = {0}, [0]
            while stack:
                x = stack.pop()
                for y in range(m):
                    if adj[x, y] and y not in seenc:
                        seenc.add(y)
                        stack.append(y)
            # size of largest connected component
            comps, left = [], set(range(m))
            while left:
                s0 = left.pop()
                comp, st = {s0}, [s0]
                while st:
                    x = st.pop()
                    for y in list(left):
                        if adj[x, y]:
                            left.discard(y)
                            comp.add(y)
                            st.append(y)
                comps.append(len(comp))
            cluster[f"largest_component_k{k}"] = max(comps) / m
        off = R[~torch.eye(m, dtype=torch.bool)]
        cluster["median_pair_rank"] = int(off.median().item())

    # did any doc the agent saw sit next to the evidence cluster?
    seen = list({h["docid"] for s in t["steps"] if s["tool"] == "search" for h in s["hits"]})
    seen_idx = [pos[d] for d in seen if d in pos and d not in set(t["evidence"]) | set(t["gold"])]
    reach = None
    if seen_idx and tgt:
        S = D[seen_idx] @ D.T
        best = []
        for row in S:
            tv = row[tgt].max()
            best.append(int((row > tv).sum().item()))  # rank of nearest evidence doc among this doc's neighbours
        reach = min(best)

    result["questions"].append({
        "qid": t["qid"], "correct": t["correct"], "n_evid": len(tgt),
        "agent_query_ranks": r_any[:nq], "agent_query_gold_ranks": r_gold[:nq],
        "clue_ranks": r_any[nq:nq + nc], "clue_gold_ranks": r_gold[nq:nq + nc], "clues": cl,
        "question_rank": r_any[-1] if texts else None, "question_gold_rank": r_gold[-1] if texts else None,
        "cluster": cluster, "seen_docs_nearest_evidence_rank": reach,
    })
    print(t["qid"], "done", flush=True)

json.dump(result, open(out_path, "w"))
print("wrote", out_path)
