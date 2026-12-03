"""Turn Mukund's raw qwen_client trajectories into one structured record per question, plus a
readable text file per question for manual reading.

usage: python extract.py RAW_DIR EVAL_CSV DATASET_JSONL QRELS_DIR OUT_JSONL TXT_DIR
"""
import ast
import csv
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

raw_dir, eval_csv, dataset_jsonl, qrels_dir, out_jsonl, txt_dir = sys.argv[1:7]
os.makedirs(txt_dir, exist_ok=True)


def qrels(path):
    d = defaultdict(set)
    for line in open(path):
        qid, _, docid, rel = line.split()
        if int(rel) > 0:
            d[qid].add(docid)
    return d


evidence = qrels(f"{qrels_dir}/qrel_evidence.txt")
gold = qrels(f"{qrels_dir}/qrel_golds.txt")
data = {}
for line in open(dataset_jsonl):
    d = json.loads(line)
    data[str(d["query_id"])] = {"question": d["query"], "answer": d["answer"]}
judge = {r["query_id"]: r for r in csv.DictReader(open(eval_csv))}


def parse_call(fc):
    if isinstance(fc, str):
        fc = ast.literal_eval(fc)
    name = fc.get("name", "").replace("search-server-", "")
    args = fc.get("arguments", "{}")
    try:
        args = json.loads(args) if isinstance(args, str) else args
    except Exception:
        args = {"raw": args}
    return name, args


def label(docid, qid):
    if docid in gold.get(qid, ()):
        return "G"
    if docid in evidence.get(qid, ()):
        return "E"
    return "-"


def make_step(call_msg, result, reasoning, qid):
    name, args = parse_call(call_msg["function_call"])
    step = {"tool": name, "args": args, "reasoning": reasoning}
    if name == "search":
        try:
            hits = json.loads(result)
        except Exception:
            hits = []
        step["hits"] = [{"docid": str(h.get("docid")), "score": h.get("score"),
                         "label": label(str(h.get("docid")), qid),
                         "snippet": h.get("snippet", "")} for h in hits if isinstance(h, dict)]
    else:
        step["docid"] = str(args.get("docid", ""))
        step["label"] = label(step["docid"], qid)
        step["doc_chars"] = len(result)
    return step


def parse_messages(msgs, qid):
    """A turn may hold several calls followed by their results (A A F F): pair them in order."""
    steps, pending, final = [], "", ""
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "assistant" and m.get("function_call"):
            calls = []
            while i < len(msgs) and msgs[i].get("role") == "assistant" and msgs[i].get("function_call"):
                calls.append(msgs[i])
                i += 1
            results = []
            while i < len(msgs) and msgs[i].get("role") == "function":
                results.append(msgs[i].get("content", ""))
                i += 1
            for j, c in enumerate(calls):
                steps.append(make_step(c, results[j] if j < len(results) else "", pending if j == 0 else "", qid))
            pending = ""
            continue
        if m.get("role") == "assistant":
            pending += m.get("reasoning_content") or ""
            if (m.get("content") or "").strip():
                final = m["content"]
        i += 1
    return steps, pending, final


def write_txt(rec):
    with open(f"{txt_dir}/{rec['qid']}.txt", "w") as t:
        t.write(f"QID {rec['qid']} | correct={rec['correct']} | gold answer: {rec['answer']} | predicted: {rec['pred']} | confidence: {rec['confidence']}\n")
        t.write(f"evidence docs: {rec['evidence']}  gold docs: {rec['gold']}\n\nQUESTION:\n{rec['question']}\n")
        for k, s in enumerate(rec["steps"], 1):
            t.write(f"\n===== STEP {k} =====\n[THINKING]\n{s['reasoning'].strip()[:3000]}\n")
            if s["tool"] == "search":
                t.write(f"[SEARCH] {s['args'].get('query', s['args'])}\n")
                for h in s["hits"]:
                    head = " ".join(h["snippet"].split())[:220]
                    score = h["score"] if h["score"] is None else round(h["score"], 3)
                    t.write(f"   {h['label']} {h['docid']:>6} {score} | {head}\n")
            else:
                t.write(f"[OPEN] {s['docid']} ({s['label']}) {s['doc_chars']} chars\n")
        t.write(f"\n===== FINAL =====\n[THINKING]\n{rec['final_reasoning'].strip()[:3000]}\n[ANSWER]\n{rec['final'].strip()[:2000]}\n")


# keep the latest attempt per question
files = {}
for f in glob.glob(f"{raw_dir}/run_*.json.gz"):
    qid, att = os.path.basename(f)[4:].split(".")[:2]
    if qid not in files or att > files[qid][0]:
        files[qid] = (att, f)

with open(out_jsonl, "w") as out:
    for qid, (_, f) in sorted(files.items(), key=lambda x: int(x[0])):
        raw = json.load(gzip.open(f))
        steps, final_reasoning, final = parse_messages(raw["response"], qid)
        j = judge.get(qid, {})
        rec = {"qid": qid, "question": data.get(qid, {}).get("question", ""),
               "answer": data.get(qid, {}).get("answer", ""),
               "evidence": sorted(evidence.get(qid, ())), "gold": sorted(gold.get(qid, ())),
               "correct": j.get("judge_correct") == "True", "pred": j.get("predicted_answer", ""),
               "confidence": j.get("confidence", ""), "final": final, "final_reasoning": final_reasoning,
               "steps": steps, "n_calls": len(raw.get("calls", []))}
        out.write(json.dumps(rec) + "\n")
        write_txt(rec)
print("wrote", len(files), "questions;", sum(1 for _ in open(out_jsonl)), "records")
