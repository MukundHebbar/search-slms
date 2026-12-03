"""Grade Harness-Search episodes with the same Qwen3-32B judge and compare with the run2 baseline on the same questions."""
import asyncio, json, sys
from collections import Counter
from openai import AsyncOpenAI
sys.path.insert(0, sys.path[0])
from bcp_eval import GRADER_TEMPLATE, parse_judge_response

OUT, BASE = sys.argv[1], sys.argv[2]
DATA = {str(d["query_id"]): d for d in map(json.loads, open(f"{sys.path[0]}/data/browsecomp_plus_decrypted.jsonl"))}
E = [json.loads(l) for l in open(f"{OUT}/episodes.jsonl")]
cl = AsyncOpenAI(base_url="http://127.0.0.1:8104/v1", api_key="EMPTY", timeout=1800)
sem = asyncio.Semaphore(32)

async def grade(e):
    async with sem:
        d = DATA[e["qid"]]
        r = await cl.chat.completions.create(model="Qwen/Qwen3-32B", max_tokens=4096, temperature=0.7, top_p=0.8, extra_body={"top_k": 20},
            messages=[{"role": "user", "content": GRADER_TEMPLATE.format(question=d["query"], response=e["final"] or "", correct_answer=d["answer"])}])
        j = parse_judge_response(r.choices[0].message.content or "")
        e["correct"] = j.get("correct") is True
        return e

async def main():
    G = await asyncio.gather(*[grade(e) for e in E])
    json.dump(G, open(f"{OUT}/graded.json", "w"))
    base = {e["qid"]: e for e in json.load(open(f"{BASE}/graded.json")) if e["cond"] == "baseline"}
    hs = {e["qid"]: e for e in G}
    qs = sorted(set(base) & set(hs), key=int)
    n = len(qs)
    for name, R in (("baseline (official harness)", base), ("Harness-Search", hs)):
        v = [R[q] for q in qs]
        print(f"  {name:28s} accuracy {sum(e['correct'] for e in v)}/{n} = {100*sum(e['correct'] for e in v)/n:.0f}% | gold seen {sum(e['gold_seen'] for e in v)} | "
              f"searches/q {sum(len(e['searches']) for e in v)/n:.1f} | opens/q {sum(len(e['opened']) for e in v)/n:.1f} | "
              f"LLM calls/q {sum(e.get('calls', 0) for e in v)/n:.0f} | tokens/q {sum(e['prompt_tokens']+e['completion_tokens'] for e in v)/n/1e3:.0f}K | "
              f"latency/q {sum(e['latency_s'] for e in v)/n:.0f}s | ends {dict(Counter(e['end'] for e in v))}")
    print(f"  Harness-Search fixes {sum(hs[q]['correct'] and not base[q]['correct'] for q in qs)}, breaks {sum(base[q]['correct'] and not hs[q]['correct'] for q in qs)}")
    print(f"  gold doc curated in {sum(bool(hs[q].get('gold_curated')) for q in qs)}/{n}; mean auditor calls {sum(len(hs[q].get('audits', [])) for q in qs)/n:.1f}; "
          f"policy turns cut off {sum(hs[q].get('policy_truncated', 0) for q in qs)}")

asyncio.run(main())
