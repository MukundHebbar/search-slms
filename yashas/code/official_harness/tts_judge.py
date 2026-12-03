"""Grade episodes.jsonl with Qwen3-32B and the official evaluate_run.py grader prompt, then compare conditions."""
import asyncio, json, sys
from collections import defaultdict
from openai import AsyncOpenAI
sys.path.insert(0, sys.path[0])
from bcp_eval import GRADER_TEMPLATE, parse_judge_response  # official BrowseComp-Plus grader (Mukund's judge)

OUT = sys.argv[1]
DATA = {str(d["query_id"]): d for d in map(json.loads, open(f"{sys.path[0]}/data/browsecomp_plus_decrypted.jsonl"))}
E = [json.loads(l) for l in open(f"{OUT}/episodes.jsonl")]
cl = AsyncOpenAI(base_url="http://127.0.0.1:8104/v1", api_key="EMPTY", timeout=1800)
sem = asyncio.Semaphore(32)

async def grade(e):
    async with sem:
        d = DATA[e["qid"]]
        prompt = GRADER_TEMPLATE.format(question=d["query"], response=e["final"] or "", correct_answer=d["answer"])
        r = await cl.chat.completions.create(model="Qwen/Qwen3-32B", messages=[{"role": "user", "content": prompt}],
                                             max_tokens=4096, temperature=0.7, top_p=0.8, extra_body={"top_k": 20})
        j = parse_judge_response(r.choices[0].message.content or "")
        e["correct"] = j.get("correct") is True
        e["judge"] = j
        return e

async def main():
    graded = await asyncio.gather(*[grade(e) for e in E])
    json.dump(graded, open(f"{OUT}/graded.json", "w"))
    by = defaultdict(dict)
    for e in graded:
        by[e["cond"]][e["qid"]] = e
    qs = sorted(set(by["baseline"]) & set(by["briefing"]), key=int)
    print(f"\nquestions with both conditions: {len(qs)}")
    for c in ("baseline", "briefing"):
        v = [by[c][q] for q in qs]
        n = len(v)
        ends = defaultdict(int)
        for e in v: ends[e["end"]] += 1
        print(f"  {c:9s} accuracy {sum(e['correct'] for e in v)}/{n} = {100*sum(e['correct'] for e in v)/n:.0f}% | "
              f"gold seen {sum(e['gold_seen'] for e in v)} | evidence seen {sum(e['evid_seen'] for e in v)} | "
              f"searches/q {sum(len(e['searches']) for e in v)/n:.1f} | opens/q {sum(len(e['opened']) for e in v)/n:.1f} | "
              f"tokens/q {sum(e['prompt_tokens']+e['completion_tokens'] for e in v)/n/1e3:.0f}K | latency/q {sum(e['latency_s'] for e in v)/n:.0f}s | ends {dict(ends)}")
    b, r = by["baseline"], by["briefing"]
    print(f"  flips: briefing fixes {sum(r[q]['correct'] and not b[q]['correct'] for q in qs)}, breaks {sum(b[q]['correct'] and not r[q]['correct'] for q in qs)}")
    print(f"  briefing contained evidence for {sum(r[q]['briefing_has_evidence'] for q in qs)}/{len(qs)} test questions")

asyncio.run(main())
