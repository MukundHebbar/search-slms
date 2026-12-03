# BrowseComp-Plus run `bcp_u100_s42_r6`

| Metric | qwen3.5-4b | qwen3.5-9b |
|---|---|---|
| Accuracy (pass@1, %) | 25.0 | 34.0 |
| Evidence recall (%) | 50.4 | 50.7 |
| Gave a final answer / judged correct | 29 / 25 | 40 / 34 |
| Completion rate | 0.29 | 0.40 |
| Questions finished / planned | 100/100 | 99/100 |
| GPUs (answering) / concurrency | 4 / 48 | 4 / 33 |
| Retriever processes / vLLM servers / driver processes | 2 / 3 / 4 | 2 / 3 / 4 |
| Retriever check vs stock server (exact docid order) | 600/600 | 600/600 |
| Startup: job start to services ready (s) | 112.0 | 115.4 |
| Startup: slowest retriever (s) | 91.5 | 93.7 |
| Startup: slowest vLLM server (s) | 72.4 | 76.5 |
| **Answering wall time (s)** | 693.5 | 896.7 |
| Questions per minute | 8.7 | 6.6 |
| Question latency p50 / p95 (s) | 174 / 535 | 173 / 593 |
| LLM calls per question (mean) | 16.8 | 16.2 |
| Searches per question (mean) | 16.4 | 15.8 |
| Questions hitting the 20-call limit | 59 | 52 |
| Input tokens per question (mean) | 439201.4 | 418655.2 |
| Generated tokens per question (mean) | 4874.2 | 4258.9 |
| Calls cut at 10,000 tokens | 15 | 11 |
| Decode tok/s per call (p50) | 21.4 | 20.2 |
| Search latency p50 / p95 (s) | 0.201 / 0.666 | 0.171 / 0.485 |
| Prefix-cache hit rate (mean over servers) | 0.88 | 0.88 |
| Cached share of input tokens (client side) | 0.88 | 0.88 |
| Preemptions (sum over servers) | 0 | 0 |
| Infra retries / tool errors | 0 / 1 | 0 / 0 |
| Judge engine startup (s) | 93.7 | 226.8 |
| Judge grading time (s) | 13.3 | 14.9 |
| Judgments per second | 2.2 | 2.7 |
| GPU-seconds per question (answering) | 27.7 | 36.2 |

Full details: `report.json`. Raw data: per-model `calls*.jsonl`, `tools*.jsonl`, `questions*.jsonl`, `timeline*.tsv`, `metrics/`, `eval/`.

## Run notes

**Setup.** BrowseComp-Plus test, uniform 100-question subset, seed 42 (`results/manifests/bcp_test_u100_seed42.json`). Both models used the same 100 questions and the same layout: one node, 4× L40S. GPU 0 ran 2 retriever processes; GPUs 1–3 ran one vLLM 0.32.0 server each; 4 driver processes ran the questions. The judge was Qwen3-32B, tensor parallel 4, vLLM 0.9.0.1, batch 64, thinking off. The models ran one after the other on node07 (4B) and node08 (9B), because a labmate held 1–2 of the account's 8 GPUs.

**Questions in flight.** Set per model from each vLLM server's KV-cache capacity: floor(KV tokens ÷ 60,000) per server.
- 4B: 973,016 tokens per GPU → 16 per server → **48 in flight**.
- 9B: 681,060 tokens per GPU → 11 per server → **33 in flight**.

With 100 in flight, the KV cache thrashed (attempt r5, archived). The 60K rule is conservative: peak KV use stayed around 50–67%.

**Retrieval.** The upstream retriever ran through `runner/retriever_server.py` with three throughput fixes. Before each run, both retriever processes returned the same top-5 document IDs in the same order as the stock server on 300 recorded queries (600/600). The snippet self-test was 500/500 identical on the 200 longest plus 300 random documents.

**9B, question 873: infrastructure failure, retried separately.** At 03:34:54 the MCP 1.9.4 SSE client in one driver process logged `Error in post_writer` and dropped a search request. Qwen-Agent's tool call has no timeout, so the trajectory hung until the job was cancelled at 03:57:58. That was 1 search in about 3,300 across both runs.
- The other 99 questions finished normally. The 9B **answering wall time (896.7 s)** covers those 99 and excludes the hang. The 9B `driver_wall_s` (1,681 s) includes it.
- Question 873 was rerun alone as `bcp_u100_s42_r6_retry873`: 62 s, incomplete after 20 calls. Its trajectory was added to this run before judging, so the judge saw all 100.
- The driver now times out tool calls after 300 s and retries the question with a fresh MCP session.

**Scoring.** As the spec requires, trajectories that used all 20 LLM calls, or whose last call hit the 10,000-token cap before answering, are incomplete. The official evaluator counts them as wrong without judging them. Calibration error needs at least 100 confidence scores, so it is reported as 0.
