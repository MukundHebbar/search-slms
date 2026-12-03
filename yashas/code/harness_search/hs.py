"""Harness-Search (arXiv 2610.05382) on BrowseComp-Plus with Qwen3.5-9B in every role.

Roles (all the same frozen 9B):
  Retrieval Policy  proposes one action per turn from a restricted action set; sees only the working memory and
                    the last 5 action-observation pairs (not the full history).
  Memory Operator   the only writer of the working memory: Relevance Judge annotates every retrieved/read doc,
                    Direction Planner writes the new search direction on redirect, curate is validated and committed.
  Summary Auditor   on `end`, tries to answer from the curated evidence only and checks completeness,
                    groundedness and coherence; if insufficient, writes the gap back and forces a redirect.
Working memory: question, candidate pool (all docs seen, with relevance notes), curated evidence (<= 60),
current direction, ledger of explored / unsuccessful / unresolved directions.
State machine: after 5 searches since the last curate only `curate` is allowed; after `curate` only `redirect`
or `end`. Budget: 40 policy turns.
Same retriever (Qwen3-Embedding-8B, top-5, 512-token snippets), corpus, test questions and judge as the baseline
in tts.py. Not implemented: grep_corpus (regex over the raw corpus) and the paper's hybrid BM25+reranker search.

usage: python hs.py run OUT_DIR
"""
import asyncio
import json
import os
import re
import sys
import time

import tts
from tts import DATA, GOLD, POS, TEST, NOUS_SYSTEM, Retriever, client, fuse, load_corpus, parse_tool_calls, snippet

OUT = sys.argv[2]
T_MAX, S_MAX, B_MAX, RECENT = int(os.environ.get("T_MAX", "40")), 5, 60, 5
READ_CAP_TOK = 8000
POLICY_TOKENS, AUDIT_TOKENS = 8000, 8000

TOOL_SPECS = {
    "search": {"description": "Search the collection. Returns the top-5 documents with docid, score and the beginning of each document.",
               "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    "fan_out_search": {"description": "Run up to 5 complementary search queries at once and return the fused top-5 documents.",
                       "parameters": {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}}, "required": ["queries"]}},
    "read": {"description": "Read the full content of one document by its docid.",
             "parameters": {"type": "object", "properties": {"docid": {"type": "string"}}, "required": ["docid"]}},
    "review_docs": {"description": "Show again the beginnings of documents already in the candidate pool (no new search).",
                    "parameters": {"type": "object", "properties": {"docids": {"type": "array", "items": {"type": "string"}}}, "required": ["docids"]}},
    "curate": {"description": "Propose changes to the curated evidence set: documents to add (from the candidate pool) and to remove.",
               "parameters": {"type": "object", "properties": {"add_ids": {"type": "array", "items": {"type": "string"}}, "remove_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["add_ids"]}},
    "redirect": {"description": "Ask for a new search direction, giving your reasoning and the docids that motivate it.",
                 "parameters": {"type": "object", "properties": {"reasoning": {"type": "string"}, "docids": {"type": "array", "items": {"type": "string"}}}, "required": ["reasoning"]}},
    "end": {"description": "Propose to stop: the curated evidence should be enough to answer. The auditor will check it.",
            "parameters": {"type": "object", "properties": {"reasoning": {"type": "string"}}, "required": ["reasoning"]}},
}
EXPLORE = ["search", "fan_out_search", "read", "review_docs", "curate", "redirect", "end"]


def system_for(allowed):
    descs = "\n".join(json.dumps({"type": "function", "function": {"name": n, **TOOL_SPECS[n]}}, ensure_ascii=False) for n in allowed)
    return NOUS_SYSTEM.format(tool_descs=descs)


def jparse(text, kind="dict"):
    m = re.search(r"\[.*\]" if kind == "list" else r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


async def llm(prompt, max_tokens, think, system=None, retries=3):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    for attempt in range(retries):
        try:
            r = await client().chat.completions.create(
                model=tts.MODEL, messages=msgs, max_tokens=max_tokens, temperature=0.7, top_p=0.8,
                extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": think}})
            return r.choices[0].message.content or "", r.choices[0].finish_reason, r.usage
        except Exception:  # noqa: BLE001
            await asyncio.sleep(3 + 3 * attempt)
    return "", "error", None


def title_of(docid):
    m = re.search(r"title:\s*(.+)", tts.TEXT.get(docid, "")[:400])
    return m.group(1).strip()[:120] if m else docid


class Episode:
    def __init__(self, retr, q):
        self.retr, self.q = retr, q
        self.question = DATA[q]["query"]
        self.pool = {}          # docid -> {"relevant": bool, "note": str, "read": bool}
        self.curated = []       # docids
        self.intent = "Start: identify the entity described by the question's most distinctive clues."
        self.ledger = {"explored": [], "unsuccessful": [], "unresolved": []}
        self.recent = []        # (action_str, observation_full, observation_compact)
        self.s = 0
        self.after_curate = False
        self.force_redirect = False
        self.log = {"qid": q, "cond": "harness_search", "searches": [], "opened": [], "actions": [], "audits": [],
                    "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "policy_truncated": 0}

    def count(self, usage):
        self.log["llm_calls"] += 1
        if usage:
            self.log["prompt_tokens"] += usage.prompt_tokens
            self.log["completion_tokens"] += usage.completion_tokens

    # ---------------- memory operator
    async def judge(self, docs, read=False):
        """Relevance Judge: annotate docs (list of (docid, text)) and add them to the candidate pool."""
        if not docs:
            return
        body = "\n".join(f"<doc docid={d}>\n{t}\n</doc>" for d, t in docs)
        task = ("For each document, decide whether it is relevant (matches at least one specific clue of the question, "
                "or names an entity that could be the answer or a step towards it) and write a short note "
                + ("(up to 80 words) with the key facts it contains that bear on the question." if read else
                   "(up to 25 words) saying which clue it matches or what it is about."))
        out, fin, u = await llm(f"QUESTION:\n{self.question}\n\nDOCUMENTS:\n{body}\n\n{task}\nReply with JSON only: "
                                '[{"docid": "...", "relevant": true, "note": "..."}, ...]', 2500, think=False)
        self.count(u)
        parsed = jparse(out, "list")
        notes = {str(x.get("docid")): x for x in parsed if isinstance(x, dict)} if isinstance(parsed, list) else {}
        for d, _ in docs:
            x = notes.get(d, {})
            prev = self.pool.get(d, {})
            self.pool[d] = {"relevant": bool(x.get("relevant", prev.get("relevant", False))),
                            "note": str(x.get("note") or prev.get("note") or "")[:600],
                            "read": prev.get("read", False) or read}

    async def plan(self, reasoning, docids):
        """Direction Planner: retire the current direction into the ledger and write a new one."""
        out, fin, u = await llm(
            f"QUESTION:\n{self.question}\n\n{self.memory_view(compact=True)}\n\nThe policy asks for a new direction.\n"
            f"Its reasoning: {reasoning}\nDocuments it points to: {', '.join(docids) or 'none'}\n\n"
            "Classify the current direction as explored (it produced what it could), unsuccessful (it found nothing useful) "
            "or unresolved (promising but incomplete), and write the next search direction: a concrete goal that is different "
            "from the explored and unsuccessful ones and targets what is still unknown. Reply with JSON only: "
            '{"current_status": "explored|unsuccessful|unresolved", "new_direction": "...", "why": "..."}', 1200, think=False)
        self.count(u)
        j = jparse(out) or {}
        status = str(j.get("current_status", "unresolved"))
        self.ledger.get(status if status in self.ledger else "unresolved").append(self.intent[:200])
        self.intent = str(j.get("new_direction") or reasoning or self.intent)[:400]
        return f"New direction: {self.intent}"

    def commit_curate(self, add_ids, remove_ids):
        msgs = []
        for d in remove_ids or []:
            d = str(d)
            if d in self.curated:
                self.curated.remove(d)
            else:
                msgs.append(f"{d} not in curated set")
        for d in add_ids or []:
            d = str(d)
            if d not in self.pool:
                msgs.append(f"rejected {d}: not in candidate pool")
            elif d in self.curated:
                msgs.append(f"{d} already curated")
            elif len(self.curated) >= B_MAX:
                msgs.append(f"rejected {d}: evidence capacity {B_MAX} reached")
            else:
                self.curated.append(d)
        return f"Curated evidence now {len(self.curated)} docs." + (" " + "; ".join(msgs) if msgs else "")

    # ---------------- summary auditor
    async def audit(self, must_answer=False):
        ev = "\n".join(f"<doc docid={d} title={title_of(d)!r}>\nNOTE: {self.pool[d]['note']}\n{snippet(d, 400)}\n</doc>"
                       for d in self.curated) or "(no curated evidence)"
        relevant_uncurated = [d for d, v in self.pool.items() if v["relevant"] and d not in self.curated][:15]
        extra = ("\n\nOther documents marked relevant (notes only):\n" + "\n".join(f"[{d}] {title_of(d)}: {self.pool[d]['note']}" for d in relevant_uncurated)) if must_answer else ""
        instruction = ("The search budget is exhausted: give your best answer now from the evidence (verdict must be answer_ready)."
                       if must_answer else
                       "Decide whether the curated evidence is sufficient. Check (1) completeness: every constraint of the question "
                       "is covered; (2) groundedness: the answer is stated or directly implied by the evidence; (3) coherence: the "
                       "evidence forms one consistent chain. If anything is missing, say exactly what.")
        out, fin, u = await llm(
            f"You are the Summary Auditor of a research team.\n\nQUESTION:\n{self.question}\n\nCURATED EVIDENCE:\n{ev}{extra}\n\n"
            f"{instruction}\nReply with JSON only: "
            '{"verdict": "answer_ready|search_more", "exact_answer": "...", "explanation": "... cite docids in [] ...", '
            '"confidence": "0-100%", "gap": "what is missing (if search_more)"}', AUDIT_TOKENS, think=True)
        self.count(u)
        j = jparse(out) or {}
        self.log["audits"].append({"verdict": j.get("verdict"), "answer": j.get("exact_answer"), "gap": j.get("gap"), "finish": fin})
        return j

    # ---------------- policy view
    def memory_view(self, compact=False):
        cur = "\n".join(f"  [{d}] {title_of(d)} — {self.pool[d]['note']}" for d in self.curated) or "  (empty)"
        rel = [d for d, v in self.pool.items() if v["relevant"] and d not in self.curated]
        irrel = sum(1 for v in self.pool.values() if not v["relevant"])
        pool = "\n".join(f"  [{d}] {title_of(d)} — {self.pool[d]['note']}" + (" (read)" if self.pool[d]["read"] else "")
                         for d in rel[:25]) or "  (none)"
        led = "\n".join(f"  {k}: " + ("; ".join(v[-6:]) if v else "-") for k, v in self.ledger.items())
        return (f"WORKING MEMORY\nCurrent search direction: {self.intent}\nProgress ledger:\n{led}\n"
                f"Curated evidence ({len(self.curated)}/{B_MAX}):\n{cur}\n"
                f"Candidate pool: {len(self.pool)} documents seen; relevant but not curated:\n{pool}\n  ({irrel} judged irrelevant)")

    def allowed(self):
        if self.force_redirect:
            return ["redirect"]
        if self.after_curate:
            return ["redirect", "end"]
        if self.s >= S_MAX:
            return ["curate"]
        return EXPLORE

    def policy_prompt(self, allowed):
        rec = []
        for i, (a, full, comp) in enumerate(self.recent[-RECENT:]):
            last = i == len(self.recent[-RECENT:]) - 1
            rec.append(f"{i + 1}. {a}\n{full if last else comp}")
        return (f"You are the Retrieval Policy of a research team answering a hard question by searching ~100,000 web documents. "
                f"You choose the next action. A Memory Operator keeps the working memory below (you cannot edit it directly), "
                f"and a Summary Auditor checks the evidence when you propose to end.\n\nQUESTION:\n{self.question}\n\n"
                f"{self.memory_view()}\n\nRECENT ACTIONS (oldest first):\n" + ("\n\n".join(rec) or "(none yet)") +
                f"\n\nState: {self.s} searches since the last curate (max {S_MAX}). Allowed actions now: {', '.join(allowed)}.\n"
                "Call exactly ONE tool.")

    # ---------------- tools
    async def do_search(self, queries):
        res = self.retr.search(queries, k=5 if len(queries) == 1 else 20)
        for qq, r in zip(queries, res):
            self.log["searches"].append({"query": qq, "docids": [d for d, _ in r[:5]]})
        docs = [d for d, _ in res[0]] if len(queries) == 1 else fuse(res, top=5)
        await self.judge([(d, snippet(d)) for d in docs])
        full = "\n".join(f"<doc docid={d} title={title_of(d)!r}> judged {'RELEVANT' if self.pool[d]['relevant'] else 'irrelevant'}: {self.pool[d]['note']}\n{snippet(d)}\n</doc>" for d in docs)
        comp = "\n".join(f"  [{d}] {title_of(d)} — {'RELEVANT' if self.pool[d]['relevant'] else 'irrelevant'}: {self.pool[d]['note']}" for d in docs)
        return full, comp

    async def step(self, name, args):
        if name in ("search", "fan_out_search"):
            qs = [str(args.get("query", ""))] if name == "search" else [str(x) for x in (args.get("queries") or [])][:5]
            qs = [x for x in qs if x.strip()] or [self.question]
            self.s += 1
            return await self.do_search(qs)
        if name == "read":
            d = str(args.get("docid", ""))
            if d not in tts.TEXT:
                return f"Error: docid {d} not found.", f"read {d}: not found"
            self.log["opened"].append(d)
            ids = tts.SNIP.encode(tts.TEXT[d], add_special_tokens=False)[:READ_CAP_TOK]
            text = tts.SNIP.decode(ids, skip_special_tokens=True)
            await self.judge([(d, text)], read=True)
            return (f"<doc docid={d} title={title_of(d)!r}>\n{text}\n</doc>\nMemory note: {self.pool[d]['note']}",
                    f"  read [{d}] {title_of(d)} — {self.pool[d]['note']}")
        if name == "review_docs":
            ds = [str(x) for x in (args.get("docids") or []) if str(x) in self.pool][:5]
            full = "\n".join(f"<doc docid={d} title={title_of(d)!r}> note: {self.pool[d]['note']}\n{snippet(d)}\n</doc>" for d in ds) or "No such documents in the pool."
            return full, "  reviewed " + ", ".join(ds)
        if name == "curate":
            msg = self.commit_curate(args.get("add_ids"), args.get("remove_ids"))
            self.s, self.after_curate = 0, True
            return msg, msg
        if name == "redirect":
            msg = await self.plan(str(args.get("reasoning", "")), [str(x) for x in (args.get("docids") or [])])
            self.after_curate, self.force_redirect = False, False
            return msg, msg
        return f"Unknown action {name}.", f"unknown action {name}"

    async def run(self):
        t0 = time.time()
        final = None
        for turn in range(T_MAX):
            allowed = self.allowed()
            out, fin, u = await llm(self.policy_prompt(allowed), POLICY_TOKENS, think=True, system=system_for(allowed))
            self.count(u)
            calls = parse_tool_calls(out) if fin != "length" else []
            if fin == "length":
                self.log["policy_truncated"] += 1
            if not calls:
                self.recent.append(("(no valid action)", "Your previous turn produced no tool call. Think briefly and call exactly one tool.", "  no valid action"))
                continue
            name, args = calls[0]
            name = name.split("-")[-1]
            self.log["actions"].append(name)
            if name not in allowed:
                self.recent.append((f"{name} (rejected)", f"Action '{name}' is not allowed now. Allowed: {', '.join(allowed)}.", f"  {name} rejected"))
                continue
            if name == "end":
                j = await self.audit()
                if str(j.get("verdict", "")).startswith("answer_ready") and j.get("exact_answer"):
                    final = j
                    self.log["end"] = "audited_answer"
                    break
                gap = str(j.get("gap") or "the evidence is insufficient")[:300]
                self.ledger["unresolved"].append(gap)
                self.intent = f"Fill the gap: {gap}"
                self.after_curate, self.force_redirect, self.s = False, True, 0
                self.recent.append((f"end({str(args.get('reasoning', ''))[:150]})", f"Auditor: search_more. Missing: {gap}", f"  auditor rejected: {gap}"))
                continue
            full, comp = await self.step(name, args)
            act = f"{name}({json.dumps(args, ensure_ascii=False)[:200]})"
            self.recent.append((act, full, comp))
        if final is None:
            final = await self.audit(must_answer=True)
            self.log["end"] = "budget_exhausted"
        self.log["final"] = (f"Explanation: {final.get('explanation', '')}\nExact Answer: {final.get('exact_answer', '')}\n"
                             f"Confidence: {final.get('confidence', '')}")
        self.log["latency_s"] = time.time() - t0
        self.log["turns"] = turn + 1
        retrieved = {d for s in self.log["searches"] for d in s["docids"]}
        self.log["gold_seen"] = bool(GOLD[self.q] & retrieved)
        self.log["evid_seen"] = bool(POS(self.q) & retrieved)
        self.log["gold_curated"] = bool(GOLD[self.q] & set(self.curated))
        self.log["calls"] = self.log["llm_calls"]
        self.log["briefing_has_evidence"] = False
        return self.log


async def main():
    retr = Retriever()
    load_corpus()
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/episodes.jsonl"
    done = {json.loads(l)["qid"] for l in open(path)} if os.path.exists(path) else set()
    todo = [q for q in TEST if q not in done]
    print(f"harness-search episodes to run: {len(todo)}", flush=True)
    sem = asyncio.Semaphore(int(os.environ.get("CONC", "36")))
    f = open(path, "a", buffering=1)
    t0 = time.time()

    async def one(q):
        async with sem:
            try:
                return await Episode(retr, q).run()
            except Exception as e:  # noqa: BLE001
                return {"qid": q, "cond": "harness_search", "end": f"error: {str(e)[:300]}", "final": "", "searches": [], "opened": [],
                        "gold_seen": False, "evid_seen": False, "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0, "calls": 0}

    for coro in asyncio.as_completed([one(q) for q in todo]):
        e = await coro
        f.write(json.dumps(e) + "\n")
        print(f"[{time.time() - t0:5.0f}s] {e['qid']:>5} end={e['end']} turns={e.get('turns')} calls={e['calls']} searches={len(e['searches'])} "
              f"read={len(e['opened'])} audits={len(e.get('audits', []))} policy_trunc={e.get('policy_truncated')} "
              f"gold_seen={e['gold_seen']} gold_curated={e.get('gold_curated')}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
