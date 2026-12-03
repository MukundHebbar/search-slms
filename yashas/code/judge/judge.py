"""Grade extracted answers with Qwen3-32B and the official BrowseComp-Plus grader prompt (same prompt as Mukund's runs).

Fixes over the earlier version:
  * deterministic judge: greedy decoding (temperature 0) instead of sampling at 0.7;
  * a normalized exact match (case, punctuation, whitespace) of the judge-extracted answer against the gold
    answer counts as correct even if the judge says no (e.g. answers differing only in capitalisation);
  * documented label errors (label_fixes.json, each with corpus evidence) give a second, "corrected" score.
The official score never uses label_fixes.json."""
import asyncio, json, re, sys, unicodedata
from collections import Counter
from openai import AsyncOpenAI
sys.path.insert(0, "/home/yashas.kotre/browsecomp/tts")
from bcp_eval import GRADER_TEMPLATE, parse_judge_response

DATA = {str(d["query_id"]): d for d in map(json.loads, open("/home/yashas.kotre/browsecomp/tts/data/browsecomp_plus_decrypted.jsonl"))}
FIXES = json.load(open("/home/yashas.kotre/browsecomp/drtulu/label_fixes.json"))
cl = AsyncOpenAI(base_url="http://127.0.0.1:8104/v1", api_key="EMPTY", timeout=1800)
sem = asyncio.Semaphore(32)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


async def judge(question, response, answer):
    out = await cl.chat.completions.create(model="Qwen/Qwen3-32B", max_tokens=4096, temperature=0.0,
        messages=[{"role": "user", "content": GRADER_TEMPLATE.format(question=question, response=response or "", correct_answer=answer)}])
    return parse_judge_response(out.choices[0].message.content or "")


async def grade(r):
    async with sem:
        d = DATA[r["qid"]]
        j = await judge(d["query"], r["response"], d["answer"])
        ext = j.get("extracted_final_answer")
        r["extracted"] = ext
        r["judge_correct"] = j.get("correct") is True
        r["exact_match"] = bool(ext) and norm(ext) == norm(d["answer"])
        r["correct"] = r["judge_correct"] or r["exact_match"]
        r["correct_fixed"] = r["correct"]
        if not r["correct"] and r["qid"] in FIXES and r["response"].strip():
            for alt in FIXES[r["qid"]]["accept"]:
                if (ext and norm(ext) == norm(alt)) or (await judge(d["query"], r["response"], alt)).get("correct") is True:
                    r["correct_fixed"] = True
                    break
        return r


async def main():
    for path in sys.argv[1:]:
        R = json.load(open(path))
        G = await asyncio.gather(*[grade(r) for r in R])
        json.dump(G, open(path.replace(".json", ".graded.json"), "w"), indent=1)
        n = len(G)
        acc = sum(r["correct"] for r in G)
        fixed = sum(r["correct_fixed"] for r in G)
        print(f"\n== {path}\n  accuracy (official labels) {acc}/{n} = {100*acc/n:.0f}% | with documented label fixes {fixed}/{n} = {100*fixed/n:.0f}% "
              f"| exact-match rescues {sum(r['exact_match'] and not r['judge_correct'] for r in G)}")
        print(f"  with final answer {sum(bool(r['response'].strip()) for r in G)} | stop {dict(Counter(r['stop_condition'] for r in G))}")
        tc = Counter()
        for r in G:
            tc.update(r["tool_calls"])
        print(f"  tool calls/q {dict((k, round(v/n, 1)) for k, v in tc.items())} | turns/q {sum(r['turns'] for r in G)/n:.1f} | "
              f"time/q {sum(float(r['gen_seconds'] or 0) for r in G)/n:.0f}s")

asyncio.run(main())
