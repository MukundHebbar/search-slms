"""Quick end-to-end test of the "teacher as experimenter" idea on BrowseComp-Plus.

learn: on TRAIN questions (not in Mukund's 100), try a menu of query strategies, score each with the
       answer key (evidence/gold docs in the results), and pick the opening procedure (subset of
       strategies, fused) that surfaces evidence for the most training questions. -> memory.json
run:   on TEST questions (50 of Mukund's 100), run the Qwen3.5-9B agent in the official setting
       (search top-5 x 512-token snippets + get_document, 100 calls, forced answer at 75K tokens,
       Mukund's sampling) in two conditions: baseline, and briefing = the learned opening procedure's
       top documents shown before the first turn. -> episodes.jsonl

usage: python tts.py PHASE OUT_DIR   (PHASE = learn | run)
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
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from openai import AsyncOpenAI
from transformers import AutoModel, AutoTokenizer

PHASE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
M = "/scratch/mukund.hebbar/mas_slms"
INDEX = f"{M}/indexes/qwen3-embedding-8b/corpus.shard*.pkl"
EMBED = glob.glob(f"{M}/hf/hub/models--Qwen--Qwen3-Embedding-8B/snapshots/*/")[0]
SNIP_TOK = glob.glob(f"{M}/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/*/")[0]
CORPUS = "/scratch/yashas.kotre/browsecomp/skim-search-agent/data/browsecomp_plus/corpus.jsonl"
SERVERS = [f"http://127.0.0.1:{p}/v1" for p in os.environ.get("PORTS", "8001,8002,8003").split(",")]
MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
N_TRAIN, N_TEST, SEED = 100, 50, 0
MAX_CALLS, FORCE_AT, MAX_TOKENS = 100, 75000, 10000
GET_DOC_CAP_TOK = 20000
KEEP_REASONING = os.environ.get("KEEP_REASONING", "1") == "1"
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
FORCE_TEXT = ("You have now reached the maximum context length you can handle. You should stop making tool calls and, "
              "based on all the information above, think again and provide what you consider the most likely answer "
              "in the following format:\nExplanation: {your explanation for your final answer. For this explanation "
              "section only, you should cite your evidence documents inline by enclosing their docids in square "
              "brackets [] at the end of sentences. For example, [20].}\nExact Answer: {your succinct, final answer}\n"
              "Confidence: {your confidence score between 0% and 100% for your answer}")
QUERY_TEMPLATE = open(f"{HERE}/query_template.txt").read()
TOOLS = [
    {"type": "function", "function": {"name": "search", "description": "Perform a search on a knowledge source. Returns top-5 hits with docid, score, and snippet. The snippet contains the document's contents (may be truncated based on token limits).",
                                      "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_document", "description": "Retrieve a full document by its docid.",
                                      "parameters": {"type": "object", "properties": {"docid": {"type": "string", "description": "Document ID to retrieve"}}, "required": ["docid"]}}},
]


# ------------------------------------------------------------------ data
def qrels(name):
    d = defaultdict(set)
    for line in open(f"{HERE}/data/{name}"):
        q, _, doc, rel = line.split()
        if int(rel) > 0:
            d[q].add(doc)
    return d


EVID, GOLD = qrels("qrel_evidence.txt"), qrels("qrel_golds.txt")
DATA = {str(d["query_id"]): d for d in map(json.loads, open(f"{HERE}/data/browsecomp_plus_decrypted.jsonl"))}
MUK = [l.strip() for l in open(f"{HERE}/data/mukund100.txt") if l.strip()]
rng = random.Random(SEED)
TRAIN = rng.sample(sorted(set(DATA) - set(MUK), key=int), N_TRAIN)
TEST = MUK if os.environ.get("TEST_SET") == "mukund100" else random.Random(SEED).sample(MUK, N_TEST)
POS = lambda q: EVID[q] | GOLD[q]


def clues(question):
    parts = re.split(r"(?<=[.?!;])\s+|\n+|\s(?=[A-Z]\.\s)|\s(?=\d\)\s)", question)
    return [p.strip() for p in parts if len(p.split()) >= 5][:8]


# ------------------------------------------------------------------ retriever + corpus
class Retriever:
    def __init__(self):
        reps, self.lookup = [], []
        for f in sorted(glob.glob(INDEX)):
            r, l = pickle.load(open(f, "rb"))
            reps.append(np.asarray(r, dtype=np.float32))
            self.lookup += [str(x) for x in l]
        self.pos = {d: i for i, d in enumerate(self.lookup)}
        self.D = F.normalize(torch.from_numpy(np.concatenate(reps)).cuda().float(), dim=-1).half()
        self.tok = AutoTokenizer.from_pretrained(EMBED, padding_side="left")
        self.model = AutoModel.from_pretrained(EMBED, dtype=torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def search(self, queries, k=5):
        if not queries:
            return []
        out = []
        for i in range(0, len(queries), 32):
            enc = self.tok([PREFIX + q for q in queries[i:i + 32]], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            v = F.normalize(self.model(**enc).last_hidden_state[:, -1].float(), dim=-1).half()
            s, idx = (v @ self.D.T).topk(k, dim=1)
            out += [[(self.lookup[j], float(sc)) for j, sc in zip(ri, rs)] for ri, rs in zip(idx.tolist(), s.tolist())]
        return out

    @torch.no_grad()
    def neighbours(self, docids, k=5):
        idx = [self.pos[d] for d in docids if d in self.pos]
        if not idx:
            return []
        top = (self.D[idx] @ self.D.T).topk(k + 1, dim=1).indices.tolist()
        return [[self.lookup[j] for j in row if self.lookup[j] != docids[r]][:k] for r, row in enumerate(top)]


TEXT = {}


def load_corpus():
    for line in open(CORPUS):
        d = json.loads(line)
        TEXT[d["_id"]] = d["text"]


SNIP = AutoTokenizer.from_pretrained(SNIP_TOK)


def snippet(docid, n=512):
    ids = SNIP.encode(TEXT.get(docid, ""), add_special_tokens=False)
    return SNIP.decode(ids[:n], skip_special_tokens=True) if len(ids) > n else TEXT.get(docid, "")


# ------------------------------------------------------------------ LLM
clients = [AsyncOpenAI(base_url=s, api_key="EMPTY", timeout=1800) for s in SERVERS]
_rr = [0]


def client():
    _rr[0] += 1
    return clients[_rr[0] % len(clients)]


async def quick(prompt, max_tokens=900):
    """short non-thinking call used by the strategies"""
    for attempt in range(3):
        try:
            r = await client().chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.3,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            return r.choices[0].message.content or ""
        except Exception:  # noqa: BLE001
            await asyncio.sleep(3)
    return ""


def json_list(text, key):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        v = json.loads(m.group(0)).get(key, []) if m else []
        return [str(x) for x in v if str(x).strip()]
    except Exception:
        return []


# ------------------------------------------------------------------ strategies (each -> list of queries)
async def strat_queries(q):
    question = DATA[q]["query"]
    cl = clues(question)
    page, doctype, cand = await asyncio.gather(
        quick(f"Question:\n{question}\n\nFor each distinct clue in the question, write ONE sentence the way a web page about the subject would state that fact (declarative, plain words, no quotes). Reply JSON only: {{\"sentences\": [\"...\"]}}"),
        quick(f"Question:\n{question}\n\nFor each distinct clue, think what kind of web page would contain it (news article, Wikipedia infobox, award list, obituary, interview, transcript, catalog, ...) and write ONE search query combining the clue's key facts with words typical of that page. Reply JSON only: {{\"queries\": [\"...\"]}}"),
        quick(f"Question:\n{question}\n\nGuess up to 5 specific candidate answers or key entities (names) that might satisfy this question. Then for each, write a search query of the form '<candidate> <the most distinctive clue it must satisfy>'. Reply JSON only: {{\"queries\": [\"...\"]}}"),
    )
    return {"clue": cl, "question": [question], "page": json_list(page, "sentences")[:8],
            "doctype": json_list(doctype, "queries")[:8], "cand": json_list(cand, "queries")[:5]}


BASE = ["clue", "question", "page", "doctype", "cand"]


def fuse(result_lists, k=60, top=10):
    score = defaultdict(float)
    for lst in result_lists:
        for r, (d, _) in enumerate(lst):
            score[d] += 1.0 / (k + r + 1)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])][:top]


def briefing_docs(retr, sq_results, procedure):
    """sq_results: strategy -> list of top-20 result lists; procedure: {"strategies": [...], "nbr": bool}"""
    lists = [lst for s in procedure["strategies"] for lst in sq_results.get(s, [])]
    docs = fuse(lists, top=10)
    if procedure.get("nbr") and docs:
        nb = [d for row in retr.neighbours(docs[:3], k=3) for d in row]
        docs = fuse([[(d, 0) for d in docs], [(d, 0) for d in nb]], top=10)
    return docs


async def run_strategies(retr, q):
    sq = await strat_queries(q)
    res = {s: retr.search(v, k=20) for s, v in sq.items()}
    return sq, res


# ------------------------------------------------------------------ learn
async def learn():
    retr = Retriever()
    rows = await asyncio.gather(*[run_strategies(retr, q) for q in TRAIN])
    per = {}
    for q, (sq, res) in zip(TRAIN, rows):
        per[q] = {"queries": sq, "res": res}
    # single-strategy hit@5 (any query of the strategy puts evidence in its top 5)
    stats = {}
    for s in BASE:
        hits = [any(POS(q) & {d for d, _ in lst[:5]} for lst in per[q]["res"][s]) for q in TRAIN]
        nq = sum(len(per[q]["queries"][s]) for q in TRAIN) / len(TRAIN)
        stats[s] = {"hit@5_any_query": sum(hits) / len(TRAIN), "queries_per_q": nq}
    # choose the procedure: subset of strategies (+/- neighbours) whose fused top-10 holds evidence most often
    best = None
    for r in range(1, len(BASE) + 1):
        for sub in combinations(BASE, r):
            for nbr in (False, True):
                proc = {"strategies": list(sub), "nbr": nbr}
                hit = sum(bool(POS(q) & set(briefing_docs(retr, per[q]["res"], proc))) for q in TRAIN) / len(TRAIN)
                cost = sum(stats[s]["queries_per_q"] for s in sub)
                key = (hit, -cost)
                if best is None or key > best[0]:
                    best = (key, proc)
    mem = {"procedure": best[1], "train_briefing_hit": best[0][0], "strategy_stats": stats, "train_qids": TRAIN}
    json.dump(mem, open(f"{OUT}/memory.json", "w"), indent=1)
    json.dump({q: {"queries": per[q]["queries"]} for q in TRAIN}, open(f"{OUT}/train_queries.json", "w"))
    print("strategy stats:", json.dumps(stats, indent=1))
    print("learned procedure:", best[1], "| train briefing hit@10:", round(best[0][0], 3), flush=True)


# ------------------------------------------------------------------ agent
def search_tool(retr, query):
    res = retr.search([query], k=5)[0]
    return [{"docid": d, "score": round(s, 4), "snippet": snippet(d)} for d, s in res]


def get_doc_tool(docid):
    if docid not in TEXT:
        return {"error": f"docid {docid} not found"}
    ids = SNIP.encode(TEXT[docid], add_special_tokens=False)
    text = SNIP.decode(ids[:GET_DOC_CAP_TOK], skip_special_tokens=True) if len(ids) > GET_DOC_CAP_TOK else TEXT[docid]
    return {"docid": docid, "text": text}


# qwen-agent (Nous) function-calling format, as used by the official BrowseComp-Plus Qwen client: tool
# signatures as text in the system prompt, JSON <tool_call> blocks parsed from the reply, results returned
# as <tool_response> user messages, and the model's earlier thinking passed back as reasoning_content.
NOUS_SYSTEM = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tool_descs}\n</tools>\n\n"
               "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
               "<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>")
MCP_TOOLS = [
    {"name": "search-server-search", "description": "Perform a search on a knowledge source. Returns top-5 hits with docid, score, and snippet. The snippet contains the document's contents (may be truncated based on token limits).",
     "parameters": {"type": "object", "properties": {"query": {"title": "Query", "type": "string"}}, "required": ["query"]}},
    {"name": "search-server-get_document", "description": "Retrieve a full document by its docid.",
     "parameters": {"type": "object", "properties": {"docid": {"title": "Docid", "type": "string"}}, "required": ["docid"]}},
]
SYSTEM_PROMPT = NOUS_SYSTEM.format(tool_descs="\n".join(json.dumps({"type": "function", "function": f}, ensure_ascii=False) for f in MCP_TOOLS))
_TC = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_tool_calls(content):
    calls = []
    for body in _TC.findall(content or ""):
        try:
            obj = json.loads(body)
        except Exception:
            m = re.search(r"\{.*\}", body, re.S)
            try:
                obj = json.loads(m.group(0)) if m else None
            except Exception:
                obj = None
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))
    return calls


def reasoning_of(m):
    extra = getattr(m, "model_extra", None) or {}
    return getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or extra.get("reasoning_content") or extra.get("reasoning") or ""


async def episode(retr, q, cond, mem, sem):
    async with sem:
        t0 = time.time()
        prompt = QUERY_TEMPLATE.format(Question=DATA[q]["query"])
        brief_docs = []
        if cond == "briefing":
            sq, res = await run_strategies(retr, q)
            brief_docs = briefing_docs(retr, res, mem["procedure"])
            block = "\n".join(f"<doc docid={d}>\n{snippet(d, 300)}\n</doc>" for d in brief_docs)
            prompt += ("\n\nBefore you start: your team's standard opening searches for this question returned the "
                       "documents below (beginnings only; they may or may not be relevant). Check them, open promising "
                       f"ones with get_document, and continue the research.\n{block}")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        c = client()
        log = {"qid": q, "cond": cond, "briefing": brief_docs, "searches": [], "opened": [], "end": None, "calls": 0,
               "prompt_tokens": 0, "completion_tokens": 0, "max_prompt": 0}
        forced = False
        final = ""
        for call in range(MAX_CALLS + 1):
            force_now = forced or call == MAX_CALLS
            try:
                r = await c.chat.completions.create(
                    model=MODEL, messages=msgs, max_tokens=MAX_TOKENS, temperature=0.7, top_p=0.8,
                    presence_penalty=0.0, frequency_penalty=0.0,
                    extra_body={"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0,
                                "chat_template_kwargs": {"enable_thinking": True}})
            except Exception as e:  # noqa: BLE001
                log["end"] = f"error: {str(e)[:200]}"
                break
            log["calls"] += 1
            u = r.usage
            log["prompt_tokens"] += u.prompt_tokens
            log["completion_tokens"] += u.completion_tokens
            log["max_prompt"] = max(log["max_prompt"], u.prompt_tokens)
            m = r.choices[0].message
            fin = r.choices[0].finish_reason
            content = m.content or ""
            rz = reasoning_of(m)
            calls = parse_tool_calls(content) if fin != "length" else []
            if calls and not force_now:
                msgs.append({"role": "assistant", "content": content, **({"reasoning_content": rz} if rz else {})})
                outs = []
                for name, args in calls:
                    if name.endswith("get_document"):
                        out = get_doc_tool(str(args.get("docid", "")))
                        log["opened"].append(str(args.get("docid", "")))
                    elif name.endswith("search"):
                        out = search_tool(retr, str(args.get("query", "")))
                        log["searches"].append({"query": args.get("query", ""), "docids": [o["docid"] for o in out]})
                    else:
                        out = {"error": f"unknown tool {name}"}
                    outs.append(f"<tool_response>\n{json.dumps(out, indent=2, ensure_ascii=False)}\n</tool_response>")
                msgs.append({"role": "user", "content": "\n".join(outs)})
                if u.prompt_tokens + u.completion_tokens > FORCE_AT and not forced:
                    forced = True
                    msgs.append({"role": "user", "content": FORCE_TEXT})
                continue
            if fin == "length":
                log["trunc_reasoning_tail"] = rz[-2500:]
                log["trunc_content_tail"] = content[-1500:]
                log["trunc_call"] = call
            final = content
            log["end"] = "forced_answer" if force_now else ("output_truncated" if fin == "length" else "final_answer")
            break
        log["final"] = final
        log["latency_s"] = time.time() - t0
        retrieved = set(log["briefing"]) | {d for s in log["searches"] for d in s["docids"]}
        log["gold_seen"] = bool(GOLD[q] & retrieved)
        log["evid_seen"] = bool(POS(q) & retrieved)
        log["briefing_has_evidence"] = bool(POS(q) & set(log["briefing"]))
        return log


async def run():
    retr = Retriever()
    load_corpus()
    mem = json.load(open(f"{OUT}/memory.json"))
    print("procedure:", mem["procedure"], flush=True)
    sem = asyncio.Semaphore(36)
    done = set()
    path = f"{OUT}/episodes.jsonl"
    if os.path.exists(path):
        done = {(e["qid"], e["cond"]) for e in map(json.loads, open(path)) if e.get("end") and not str(e["end"]).startswith("error")}
    conds = os.environ.get("CONDS", "baseline,briefing").split(",")
    tests = TEST[: int(os.environ.get("N_TEST_RUN", len(TEST)))]
    jobs = [(q, c) for q in tests for c in conds if (q, c) not in done]
    print(f"episodes to run: {len(jobs)}", flush=True)
    f = open(path, "a", buffering=1)
    t0 = time.time()
    for coro in asyncio.as_completed([episode(retr, q, c, mem, sem) for q, c in jobs]):
        e = await coro
        f.write(json.dumps(e) + "\n")
        print(f"[{time.time() - t0:5.0f}s] {e['qid']:>5} {e['cond']:9s} end={e['end']} calls={e['calls']} searches={len(e['searches'])} "
              f"opened={len(e['opened'])} evid_seen={e['evid_seen']} brief_evid={e['briefing_has_evidence']}", flush=True)


if __name__ == "__main__":
    if PHASE == "learn":
        asyncio.run(learn())
    else:
        asyncio.run(run())
