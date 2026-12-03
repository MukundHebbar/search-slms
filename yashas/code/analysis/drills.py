"""Privileged self-teaching probe: can Qwen3.5-9B, given the answer key, write lessons that make the
same 9B better at two search sub-skills on *other* questions?

Drill 1 (relevance): given a question and the 5 previews a search returned, mark which are relevant.
  Scored against the BrowseComp-Plus evidence/gold labels.
Drill 2 (query): given a question and the queries that already failed, propose 3 new queries.
  Passes when any query puts an evidence/gold doc in the top 5 of the official Qwen3-Embedding-8B index.

Conditions on the test fold (2-fold over questions, lessons never come from the tested question):
  none       no lessons
  priv       teacher sees the answer key; a lesson is kept only if it fixes the item it came from
  priv_raw   same lessons without that check
  unpriv     same teacher without the answer key or labels (self-reflection only)

usage: python drills.py TRACES_JSONL INDEX_GLOB EMBED_MODEL CORPUS_JSONL OUT_DIR SERVERS
"""
import asyncio
import glob
import json
import os
import pickle
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from openai import AsyncOpenAI
from transformers import AutoModel, AutoTokenizer

traces_path, index_glob, embed_path, corpus_path, out_dir, servers = sys.argv[1:7]
os.makedirs(out_dir, exist_ok=True)
SEED = 0
MODEL = "Qwen/Qwen3.5-9B"
SAMPLING = dict(temperature=0.7, top_p=0.8, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}})
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
rng = random.Random(SEED)
LOG = open(f"{out_dir}/calls.jsonl", "a", buffering=1)
# cache of completed calls (tag + prompt hash) so a rerun never repeats finished work
import hashlib
from collections import Counter
CACHE, STATS = {}, Counter()
if os.path.exists(f"{out_dir}/cache.jsonl"):
    for line in open(f"{out_dir}/cache.jsonl"):
        r = json.loads(line)
        CACHE[r["key"]] = r["out"]
CACHE_F = open(f"{out_dir}/cache.jsonl", "a", buffering=1)


# ---------------------------------------------------------------- retriever (official 8B index)
class Retriever:
    def __init__(self):
        reps, self.lookup = [], []
        for f in sorted(glob.glob(index_glob)):
            r, l = pickle.load(open(f, "rb"))
            reps.append(np.asarray(r, dtype=np.float32))
            self.lookup += [str(x) for x in l]
        self.D = F.normalize(torch.from_numpy(np.concatenate(reps)).cuda().float(), dim=-1).half()
        self.tok = AutoTokenizer.from_pretrained(embed_path, padding_side="left")
        self.model = AutoModel.from_pretrained(embed_path, torch_dtype=torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def embed(self, texts, as_query=True):
        out = []
        for i in range(0, len(texts), 32):
            batch = [(PREFIX + t) if as_query else t for t in texts[i:i + 32]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            out.append(F.normalize(self.model(**enc).last_hidden_state[:, -1].float(), dim=-1).half())
        return torch.cat(out) if out else torch.empty(0)

    def search(self, queries, k=5):
        if not queries:
            return []
        top = (self.embed(queries) @ self.D.T).topk(k, dim=1).indices.cpu().tolist()
        return [[self.lookup[j] for j in row] for row in top]


# ---------------------------------------------------------------- LLM calls
clients = [AsyncOpenAI(base_url=s, api_key="EMPTY", timeout=900) for s in servers.split(",")]
sem = asyncio.Semaphore(64)
_rr = [0]


async def chat(prompt, tag, max_tokens=6000):
    key = hashlib.sha1((tag + "\0" + prompt).encode()).hexdigest()
    if key in CACHE:
        STATS[tag + ":cached"] += 1
        return CACHE[key]
    async with sem:
        c = clients[_rr[0] % len(clients)]
        _rr[0] += 1
        for attempt in range(3):
            try:
                r = await c.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                                    max_tokens=max_tokens, **SAMPLING)
                text = r.choices[0].message.content or ""
                finish = r.choices[0].finish_reason
                STATS[f"{tag}:{finish}"] += 1
                LOG.write(json.dumps({"tag": tag, "prompt": prompt[-1500:], "out": text, "finish": finish}) + "\n")
                if finish == "stop" and text:
                    CACHE[key] = text
                    CACHE_F.write(json.dumps({"key": key, "out": text}) + "\n")
                return text
            except Exception as e:  # noqa: BLE001
                err = e
                await asyncio.sleep(2 + 3 * attempt)
        LOG.write(json.dumps({"tag": tag, "error": str(err)}) + "\n")
        return ""


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    s = m.group(0)
    for cand in (s, s[: s.rfind("}") + 1]):
        try:
            return json.loads(cand)
        except Exception:
            pass
    return None


def fmt_lessons(lessons):
    if not lessons:
        return ""
    body = "\n".join(f"- When {l['trigger']}: {l['lesson']}" + (f" (Example: {l['example']})" if l.get("example") else "")
                     for l in lessons)
    return f"\nLessons from your past experience (apply them only if they fit this case):\n{body}\n"


def clean_lesson(obj, answer):
    l = (obj or {}).get("lesson") if isinstance((obj or {}).get("lesson"), dict) else obj
    if not isinstance(l, dict) or not l.get("lesson") or not l.get("trigger"):
        return None
    l = {k: str(l.get(k, ""))[:600] for k in ("trigger", "lesson", "example")}
    if answer and answer.lower() in " ".join(l.values()).lower():
        return None  # leaks the answer
    return l


# ---------------------------------------------------------------- data
T = [json.loads(l) for l in open(traces_path)]
qids = sorted(t["qid"] for t in T)
rng.shuffle(qids)
FOLD = {q: i % 2 for i, q in enumerate(qids)}
byq = {t["qid"]: t for t in T}

# drill 1 items: search steps whose 5 hits mix relevant and irrelevant docs (<=3 per question)
D1 = []
for t in T:
    cands = [s for s in t["steps"] if s["tool"] == "search" and s["hits"]
             and any(h["label"] in "GE" for h in s["hits"]) and any(h["label"] == "-" for h in s["hits"])]
    rng.shuffle(cands)
    for s in cands[:3]:
        D1.append({"qid": t["qid"], "query": s["args"].get("query", ""), "hits": s["hits"]})

# drill 2 items: a stuck point = the queries made before the first gold doc appeared (or all, if never)
D2 = []
for t in T:
    qs, first_gold = [], None
    for s in t["steps"]:
        if s["tool"] != "search":
            continue
        if any(h["label"] == "G" for h in s["hits"]):
            first_gold = True
            break
        qs.append(s["args"].get("query", ""))
    if len(qs) >= 3:
        D2.append({"qid": t["qid"], "tried": qs[-6:], "never_found": not first_gold})
print(f"drill1 items {len(D1)}, drill2 items {len(D2)}", flush=True)

need = {d for t in T for d in t["gold"] + t["evidence"]}
CORPUS = {}
for line in open(corpus_path):
    d = json.loads(line)
    if d["_id"] in need:
        CORPUS[d["_id"]] = d


def snippet_block(hits, labels=False):
    out = []
    for i, h in enumerate(hits, 1):
        lab = {"G": "  [RELEVANT: contains the answer]", "E": "  [RELEVANT: evidence]", "-": "  [not relevant]"}[h["label"]] if labels else ""
        out.append(f"<doc {i} id={h['docid']}>{lab}\n{h['snippet'][:2200]}\n</doc>")
    return "\n".join(out)


# ---------------------------------------------------------------- drill 1: relevance
def p_judge(item, lessons):
    q = byq[item["qid"]]["question"]
    return f"""You are the memory agent of a small research team answering a hard question by searching a document collection. Your teammate ran a search; below are the 5 results (each shows only the beginning of the document).

QUESTION:
{q}

{snippet_block(item['hits'])}
{fmt_lessons(lessons)}
For each document decide whether it is RELEVANT: it matches at least one specific clue of the question, or names an entity that could plausibly be the answer or a step towards it, so the team should keep or open it. Reply with JSON only:
{{"judgments": [{{"doc": 1, "relevant": true, "why": "<few words>"}}, ...]}}"""


def score_judge(item, text):
    j = parse_json(text) or {}
    marks = {}
    for x in j.get("judgments", []) if isinstance(j.get("judgments"), list) else []:
        try:
            marks[int(x.get("doc"))] = bool(x.get("relevant"))
        except Exception:
            pass
    tp = fp = fn = tn = 0
    for i, h in enumerate(item["hits"], 1):
        pred, pos = marks.get(i, False), h["label"] in "GE"
        tp += pred and pos
        fp += pred and not pos
        fn += (not pred) and pos
        tn += (not pred) and not pos
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "parsed": bool(marks), "wrong": fp + fn}


def p_teach_judge_priv(item, student_text):
    t = byq[item["qid"]]
    return f"""You are a teacher coaching a student (a small language model) who works as the memory agent of a research team. For a hard question, the team searched and the student had to mark which of 5 results are relevant. You know the true labels and the answer; the student does not, and future questions will be DIFFERENT, with different topics and answers.

QUESTION:
{t['question']}
ANSWER (for your eyes only): {t['answer']}

RESULTS WITH TRUE LABELS:
{snippet_block(item['hits'], labels=True)}

STUDENT'S JUDGMENTS:
{student_text[:3000]}

Diagnose the student's mistakes (missed relevant documents and/or false alarms). Then write ONE general lesson that would help it judge relevance correctly on future, different questions. The lesson must not mention this question's answer, names or topic; it must describe a reusable recognition pattern. Reply with JSON only:
{{"diagnosis": "<1-2 sentences>", "lesson": {{"trigger": "<when this situation arises, described generally>", "lesson": "<what to do, imperative>", "example": "<a short made-up example on a different topic>"}}}}"""


def p_teach_judge_unpriv(item, student_text):
    t = byq[item["qid"]]
    return f"""You are a coach reviewing the work of a small language model that serves as the memory agent of a research team. For a hard question, it had to mark which of 5 search results are relevant. Nobody knows the correct labels or the answer. Future questions will be DIFFERENT.

QUESTION:
{t['question']}

RESULTS:
{snippet_block(item['hits'])}

ITS JUDGMENTS:
{student_text[:3000]}

Critically review the judgments and write ONE general lesson that would help it judge relevance better on future, different questions. Do not mention this question's names or topic. Reply with JSON only:
{{"review": "<1-2 sentences>", "lesson": {{"trigger": "<when this situation arises, described generally>", "lesson": "<what to do, imperative>", "example": "<a short made-up example on a different topic>"}}}}"""


# ---------------------------------------------------------------- drill 2: queries
def p_query(item, lessons):
    q = byq[item["qid"]]["question"]
    tried = "\n".join(f"- {x}" for x in item["tried"])
    return f"""You are the researcher of a small team answering a hard question by searching a collection of ~100,000 web documents with a semantic (embedding-based) search engine that returns the 5 most similar documents to your query.

QUESTION:
{q}

The team is stuck: these recent queries did NOT find the documents needed:
{tried}
{fmt_lessons(lessons)}
Propose 3 NEW search queries that are substantially different from the ones above and more likely to surface a document that matches the question's clues. Reply with JSON only:
{{"queries": ["...", "...", "..."]}}"""


def run_queries(item, text, retr):
    qs = [str(x) for x in ((parse_json(text) or {}).get("queries") or []) if str(x).strip()][:3]
    t = byq[item["qid"]]
    pos = set(t["gold"]) | set(t["evidence"])
    res = retr.search(qs) if qs else []
    hits = [bool(pos & set(r)) for r in res]
    return {"queries": qs, "hit": any(hits), "per_query": hits, "parsed": bool(qs)}


def doc_brief(docid, n_words=220):
    d = CORPUS.get(docid)
    if not d:
        return ""
    return f"<doc id={docid} title={d.get('title', '')!r}>\n{' '.join(d['text'].split()[:n_words])}\n</doc>"


def p_teach_query_priv(item, attempt):
    t = byq[item["qid"]]
    docs = [doc_brief(d) for d in (t["gold"] + [e for e in t["evidence"] if e not in t["gold"]])[:3]]
    tried = "\n".join(f"- {x}" for x in item["tried"] + attempt["queries"])
    return f"""You are a teacher coaching a student (a small language model) who writes search queries for a research team. The search engine is semantic (embedding-based) over ~100,000 web documents and returns the top 5. You know the answer and the documents the student needed; it does not, and future questions will be DIFFERENT.

QUESTION:
{t['question']}
ANSWER (for your eyes only): {t['answer']}

DOCUMENTS THAT WOULD HAVE HELPED (beginnings):
{chr(10).join(docs)}

QUERIES THE STUDENT TRIED, NONE OF WHICH FOUND THESE DOCUMENTS:
{tried}

1. Diagnose why its queries failed to reach these documents.
2. Write ONE better query the student could have written using ONLY information in the question (no answer, no facts you only know from the documents).
3. Write ONE general lesson about query writing that would help on future, different questions. It must not mention this question's answer, names or topic.
Reply with JSON only:
{{"diagnosis": "<1-2 sentences>", "better_query": "...", "lesson": {{"trigger": "<when this situation arises, described generally>", "lesson": "<what to do, imperative>", "example": "<a short made-up example on a different topic>"}}}}"""


def p_teach_query_unpriv(item, attempt, titles):
    t = byq[item["qid"]]
    tried = "\n".join(f"- {x}  -> top results: {ts}" for x, ts in zip(item["tried"] + attempt["queries"], titles))
    return f"""You are a coach reviewing a small language model that writes search queries for a research team. The search engine is semantic (embedding-based) over ~100,000 web documents. Nobody knows the answer. Future questions will be DIFFERENT.

QUESTION:
{t['question']}

QUERIES IT TRIED (with the titles they returned); the team says none found what was needed:
{tried}

Write ONE general lesson about query writing that would help on future, different questions. Do not mention this question's names or topic. Reply with JSON only:
{{"review": "<1-2 sentences>", "lesson": {{"trigger": "<when this situation arises, described generally>", "lesson": "<what to do, imperative>", "example": "<a short made-up example on a different topic>"}}}}"""


# ---------------------------------------------------------------- lesson retrieval
_pool_vecs = {}


def pick_lessons(retr, pool, question, k=2):
    if not pool:
        return []
    key = id(pool)
    if key not in _pool_vecs:
        _pool_vecs[key] = (pool, retr.embed([f"{l['trigger']} {l['lesson']}" for l in pool], as_query=False))
    L = _pool_vecs[key][1]
    qv = retr.embed([question])
    idx = (qv @ L.T)[0].topk(min(k, len(pool))).indices.tolist()
    return [pool[i] for i in idx]


def titles_of(docids):
    return "; ".join(str(CORPUS.get(d, {}).get("title") or d) for d in docids)[:300]


async def main():
    t0 = time.time()
    retr = Retriever()
    print(f"retriever ready in {time.time() - t0:.0f}s", flush=True)
    R = {"drill1": {}, "drill2": {}, "teacher_hindsight": [], "pools": {}}

    # ---------------- drill 1
    base = await asyncio.gather(*[chat(p_judge(it, []), "d1_none") for it in D1])
    for it, txt in zip(D1, base):
        it["none"] = score_judge(it, txt)
        it["none_text"] = txt
    print(f"[d1 baseline] parsed {sum(it['none']['parsed'] for it in D1)}/{len(D1)} | calls {dict(STATS)}", flush=True)
    for train in (0, 1):
        tr = [it for it in D1 if FOLD[it["qid"]] == train and it["none"]["wrong"] > 0]
        te = [it for it in D1 if FOLD[it["qid"]] != train]
        priv_txt = await asyncio.gather(*[chat(p_teach_judge_priv(it, it["none_text"]), "d1_teach_priv", 12000) for it in tr])
        unpriv_txt = await asyncio.gather(*[chat(p_teach_judge_unpriv(it, it["none_text"]), "d1_teach_unpriv", 12000) for it in tr])
        priv = [(it, clean_lesson(parse_json(x), byq[it["qid"]]["answer"])) for it, x in zip(tr, priv_txt)]
        priv = [(it, l) for it, l in priv if l]
        unpriv = [l for l in (clean_lesson(parse_json(x), None) for x in unpriv_txt) if l]
        # validation: keep a privileged lesson only if it reduces the student's mistakes on its own item
        re_txt = await asyncio.gather(*[chat(p_judge(it, [l]), "d1_validate") for it, l in priv])
        kept = [l for (it, l), x in zip(priv, re_txt) if score_judge(it, x)["wrong"] < it["none"]["wrong"]]
        pools = {"priv": kept, "priv_raw": [l for _, l in priv], "unpriv": unpriv}
        R["pools"][f"d1_train{train}"] = {k: v for k, v in pools.items()}
        print(f"[d1 fold {train}] teach items {len(tr)} | lessons priv_raw {len(priv)} kept {len(kept)} unpriv {len(unpriv)} | calls {dict(STATS)}", flush=True)
        for cond, pool in pools.items():
            outs = await asyncio.gather(*[chat(p_judge(it, pick_lessons(retr, pool, byq[it["qid"]]["question"])), f"d1_{cond}") for it in te])
            for it, txt in zip(te, outs):
                it[cond] = score_judge(it, txt)
    R["drill1"] = [{k: v for k, v in it.items() if k not in ("hits", "none_text")} for it in D1]
    print(f"drill 1 done at {time.time() - t0:.0f}s", flush=True)

    # ---------------- drill 2
    base = await asyncio.gather(*[chat(p_query(it, []), "d2_none") for it in D2])
    for it, txt in zip(D2, base):
        it["none"] = run_queries(it, txt, retr)
    for train in (0, 1):
        tr = [it for it in D2 if FOLD[it["qid"]] == train and not it["none"]["hit"]]
        te = [it for it in D2 if FOLD[it["qid"]] != train]
        priv_txt = await asyncio.gather(*[chat(p_teach_query_priv(it, it["none"]), "d2_teach_priv", 12000) for it in tr])
        titles = [[titles_of(r) for r in retr.search(it["tried"] + it["none"]["queries"])] for it in tr]
        unpriv_txt = await asyncio.gather(*[chat(p_teach_query_unpriv(it, it["none"], ti), "d2_teach_unpriv", 12000) for it, ti in zip(tr, titles)])
        priv = []
        for it, x in zip(tr, priv_txt):
            obj = parse_json(x) or {}
            bq = str(obj.get("better_query", "")).strip()
            t = byq[it["qid"]]
            leaked = bool(bq) and t["answer"].lower() in bq.lower()
            hit = bool(bq) and not leaked and bool((set(t["gold"]) | set(t["evidence"])) & set(retr.search([bq])[0]))
            R["teacher_hindsight"].append({"qid": it["qid"], "better_query": bq, "leaked": leaked, "hit": hit,
                                           "never_found": it["never_found"]})
            l = clean_lesson(obj, t["answer"])
            if l:
                priv.append((it, l))
        unpriv = [l for l in (clean_lesson(parse_json(x), None) for x in unpriv_txt) if l]
        re_txt = await asyncio.gather(*[chat(p_query(it, [l]), "d2_validate") for it, l in priv])
        kept = [l for (it, l), x in zip(priv, re_txt) if run_queries(it, x, retr)["hit"]]
        pools = {"priv": kept, "priv_raw": [l for _, l in priv], "unpriv": unpriv}
        R["pools"][f"d2_train{train}"] = pools
        print(f"[d2 fold {train}] teach items {len(tr)} | lessons priv_raw {len(priv)} kept {len(kept)} unpriv {len(unpriv)} | calls {dict(STATS)}", flush=True)
        for cond, pool in pools.items():
            outs = await asyncio.gather(*[chat(p_query(it, pick_lessons(retr, pool, byq[it["qid"]]["question"])), f"d2_{cond}") for it in te])
            for it, txt in zip(te, outs):
                it[cond] = run_queries(it, txt, retr)
    R["drill2"] = D2
    json.dump(R, open(f"{out_dir}/results.json", "w"), indent=1)
    print(f"all done at {time.time() - t0:.0f}s", flush=True)

    # ---------------- summary
    print("\n=== DRILL 1: relevance judging (test-fold items, labels = evidence/gold) ===")
    for cond in ("none", "unpriv", "priv_raw", "priv"):
        s = {k: sum(it[cond][k] for it in D1 if cond in it) for k in ("tp", "fp", "fn", "tn")}
        n = sum(1 for it in D1 if cond in it)
        rec = s["tp"] / max(1, s["tp"] + s["fn"])
        prec = s["tp"] / max(1, s["tp"] + s["fp"])
        print(f"  {cond:9s} items {n:3d} | recall of relevant {100 * rec:5.1f}% | precision {100 * prec:5.1f}% | "
              f"F1 {100 * 2 * rec * prec / max(1e-9, rec + prec):5.1f} | false alarms {s['fp']} | parse ok {sum(it[cond]['parsed'] for it in D1 if cond in it)}/{n}")
    print("\n=== DRILL 2: query writing from a stuck point (hit = evidence/gold in top-5 for any of 3 queries) ===")
    for cond in ("none", "unpriv", "priv_raw", "priv"):
        v = [it[cond]["hit"] for it in D2 if cond in it]
        nf = [it[cond]["hit"] for it in D2 if cond in it and it["never_found"]]
        print(f"  {cond:9s} items {len(v):3d} | hit {100 * sum(v) / max(1, len(v)):5.1f}% | on never-found questions {sum(nf)}/{len(nf)}")
    th = R["teacher_hindsight"]
    print(f"\n  teacher hindsight query (answer-free) hits evidence: {sum(x['hit'] for x in th)}/{len(th)}; leaked answer {sum(x['leaked'] for x in th)}")


asyncio.run(main())
