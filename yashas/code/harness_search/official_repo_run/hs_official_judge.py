"""Grade the authors' Harness-Search answers with the same Qwen3-32B judge, compare with our baseline (run2)."""
import asyncio, json, sys
from collections import Counter
from openai import AsyncOpenAI
sys.path.insert(0, "/home/yashas.kotre/browsecomp/tts")
from bcp_eval import GRADER_TEMPLATE, parse_judge_response

rows_path, base_dir = sys.argv[1], sys.argv[2]
DATA = {str(d["query_id"]): d for d in map(json.loads, open("/home/yashas.kotre/browsecomp/tts/data/browsecomp_plus_decrypted.jsonl"))}
rows = {}
for l in open(rows_path):
    r = json.loads(l)
    rows[str(r.get("query_id"))] = r
cl = AsyncOpenAI(base_url="http://127.0.0.1:8104/v1", api_key="EMPTY", timeout=1800)
sem = asyncio.Semaphore(32)

async def grade(qid, r):
    async with sem:
        d = DATA[qid]
        resp = f"Exact Answer: {r.get('predicted_answer', '')}"
        out = await cl.chat.completions.create(model="Qwen/Qwen3-32B", max_tokens=4096, temperature=0.7, top_p=0.8, extra_body={"top_k": 20},
            messages=[{"role": "user", "content": GRADER_TEMPLATE.format(question=d["query"], response=resp, correct_answer=d["answer"])}])
        return qid, parse_judge_response(out.choices[0].message.content or "").get("correct") is True

async def main():
    res = dict(await asyncio.gather(*[grade(q, r) for q, r in rows.items()]))
    json.dump({q: {**rows[q], "correct": res[q]} for q in rows}, open(rows_path.replace(".jsonl", ".graded.json"), "w"), indent=1)
    base = {e["qid"]: e for e in json.load(open(f"{base_dir}/graded.json")) if e["cond"] == "baseline"}
    qs = sorted(set(base) & set(res), key=int)
    n = len(qs)
    print(f"questions: {n}")
    print(f"  our baseline (official-style harness): {sum(base[q]['correct'] for q in qs)}/{n}")
    print(f"  authors' Harness-Search (Qwen3.5-9B):   {sum(res[q] for q in qs)}/{n}")
    print(f"  fixes {sum(res[q] and not base[q]['correct'] for q in qs)}, breaks {sum(base[q]['correct'] and not res[q] for q in qs)}")
    keys = [k for k in ("recall", "final_answer_recall", "trajectory_recall", "num_turns", "summary_answer_ready") if any(k in rows[q] for q in qs)]
    for k in keys:
        v = [float(rows[q].get(k) or 0) for q in qs]
        print(f"  mean {k}: {sum(v)/n:.3f}")

asyncio.run(main())
