# BrowseComp-Plus on Turing: implementation plan

This plan covers how we set up and launch the BrowseComp-Plus timing experiment on Turing.

- The experiment itself (sampling, budgets, what to report) is specified in [BROWSECOMP_PLUS_TIMING_PLAN.md](BROWSECOMP_PLUS_TIMING_PLAN.md).
- Cluster facts and our account are in the top section of [TURING_GUIDE.md](TURING_GUIDE.md).
- Every pinned value (versions, revisions, paths) lives in [bcp/env.sh](bcp/env.sh).

## Status

| Step | How | State |
|---|---|---|
| Check access, account limits, driver and download speed | probes, 2026-11-29 | done |
| Build the two uv environments | `setup.sbatch`, job 76796, node07, 2 h 15 min | **done**: `.venv` 6.9 GB, `.venv-serve` 8.2 GB, JDK 21. Home is at 35 of 50 GB. |
| Stage models, data and index on node07 and node08 | `stage.sbatch all`, jobs 76850 (node07) and 76851 (node08) | **done**: both nodes hold every asset at the pinned revisions. Ledgers are in `results/staging/`. |
| Check both envs on CPU: imports, flash-attn extension, pyserini + JVM | `verify.sbatch`, job 76847, CPU-only | **done**: `verify ok`, and `~/.cache` grew by 0 MiB |
| CUDA checks and Qwen3.5 vLLM smoke test | `verify_envs.sh` at the start of preflight | with preflight (no GPUs are used for setup) |
| Write the manifest script, concurrent driver, and answer and judge job scripts | laptop: `bcp/tools/`, `bcp/runner/` | **done** |
| Preflight: 3 questions per model, plus a judge test | jobs 76892 (4B, node07), 76897 (9B, node08, 3 GPUs), 76894 (judge) | **done**: all paths work (see findings below) |
| First measured attempt, `bcp_u100_s42_20261130` | 4B on node07, job 76927 | **aborted after 19 questions: the retriever was the bottleneck** (see below). Archived in `results/aborted/`; its 1,052 searches are the stock-server reference. |
| Attempts r2–r5 | 4B on node07 | **aborted after a few minutes each** while removing bottlenecks one at a time (see below). Archived in `results/aborted/`. |
| Measured runs, run ID **`bcp_u100_s42_r6`** | 4B: answer 77065, judge 77066 (node07). 9B: answer 77067, retry of question 873 77133, judge 77134 (node08). | **done**. 4B: **25% accuracy**, 694 s answering. 9B: **34% accuracy**, 897 s answering. |
| Report | `bcp/tools/report.py` produces `results/bcp_u100_s42_r6/report.md` and `report.json` | **done**, pulled to the laptop at `results/turing/bcp_u100_s42_r6/` |
| Audit r6 outputs: every query ID, end reasons, the pinned writer's reasoning+answer bug | laptop, `bcp/tools/score.py` | **done**: all 100 IDs accounted per model, not affected by the bug, scores unchanged (see "Run r7") |
| Runner changes for the call-budget experiment, mock preflight | `preflight_mock.sbatch`, CPU-only, jobs 77204, 77205, 77210 | **done**: 21/21 checks pass |
| Run **`bcp_u100_s42_r7`**: 20 and 100 model calls on the same services | 4B: answer 77206, judge 77208 (node07). 9B: answer 77207, judge 77209 (node08). Trimming replay: 77222, 77223 (CPU). | **done**: see "Run r7 results" |
| Runner: token limit with a forced final answer (no trimming), mock preflight | `preflight_mock.sbatch`, CPU-only, job 77374 | **done**: 32/32 checks pass |
| Run `bcp_u100_s42_r8`: 100 calls, no trimming, forced answer at 75K tokens, instruction inside the newest search result | 4B answer 77376 (node07) | **stopped after 6 min**: the limit fired correctly (at call 25–28; estimate within 0.2% of the prompt sent), but the 4B ignored the instruction in 4 of 5 forced calls and asked for another search. Archived in `results/aborted/bcp_u100_s42_r8`. |
| Runner fix: instruction as a user message after the newest search result (as the Tongyi client delivers it), mock preflight | `preflight_mock.sbatch`, CPU-only, job 77394 | **done**: 32/32 checks pass |
| Run `bcp_u100_s42_r9`: as r8, instruction as a user message | 4B answer 77395 (node07); 4B judge 77396, 9B answer 77397, 9B judge 77398 held | **stopped after 9 min**: of 25 questions done, 11 answered on their own and 14 hit the limit. Of those 14, 5 answered and 9 asked for another search. None of the 9 mentioned the instruction in their reasoning, although the request shows it arrived (a fresh read, 1–3K tokens smaller as earlier reasoning is dropped). Archived in `results/aborted/bcp_u100_s42_r9_instruction-after-tool-result`. |
| Runner: Tongyi's procedure exactly (the instruction replaces the newest search result), mock preflight | `preflight_mock.sbatch`, CPU-only, jobs 77465, 77466 | **done**: 32/32 (77466). 77465 had 31/32: the routing check flagged the 3 forced calls, whose newest search has no result by design; the check now skips forced calls, whose shape section 8 checks. |
| Run `bcp_u100_s42_r10`: as r9, but the instruction replaces the newest search result, as in the Tongyi client | 4B answer 77467 → 4B judge 77468 → 9B answer 77469 → 9B judge 77470, chained (at most 4 GPUs), all on node07 (the 9B was moved off node08, where another user held 2 GPUs; Slurm estimated a 5.5 h wait) | **done**: see "Run r10 results" |
| i-DeepSearch: pinned checkout, venv on node07 scratch | `setup.sbatch install_ideepsearch.sh`, CPU-only, job 77482 | **done** (37 min): torch 2.9.0+cu128, transformers 4.57.6, venv 11 GB; their imports and the Qwen3.5 native tool template checked |
| Run `bcp_u100_s42_ids1`: i-DeepSearch observation masking, their code unmodified, our 100 questions | smoke test 77488 (4 questions); then 4B answer 77489 → 4B judge 77490 → 9B answer 77491 → 9B judge 77492, chained on node07 | **done**: see "i-DeepSearch results" |
| Runner: upstream `get_document` as an option (`BCP_GET_DOCUMENT=1`: retriever `--get-document`, prompt `QUERY_TEMPLATE`); tool counts by tool name (`get_document` no longer counted as a search; 2 misspelled `brown.search` calls in ids1 9B no longer counted either) | laptop; mock preflight 77913 (CPU-only, default path) | **done**: 32/32; the r11 driver started with exactly search + get_document |
| Run `bcp_u100_s42_r11`: r10 plus `get_document`, 9B only | 9B answer 77914 → judge 77915, node07 (4 GPUs) | **done**: **47%** (r10 42%, p = 0.33; i-DeepSearch 50%, p = 0.69), 1,579 s answering. See "Run r11 results". |
| ArcticSwarm: pinned checkout + retriever patch, venv on node-local scratch (node08 done; node09 2026-12-03, because node08's 4 GPUs were taken by another user's job until 2026-12-04 12:00); our retrieval service, configs, run script, converter (`convert.py`); `score.py` reads its records | `setup.sbatch install_arcticswarm.sh` and `stage_assets.sh`, CPU-only; laptop: `bcp/arcticswarm/` | **done** (both modes run) |
| Run `bcp_u100_s42_as1`: ArcticSwarm, Qwen3.5-9B, single agent and swarm | smoke tests; single agent (≤4 h, 2 GPUs) → judge; swarm pilot at the paper's T (stopped: too slow); 3-question check of the reduced budget; swarm, all 100 with `swarm_budget.yaml` (≤13 h, 4 GPUs) → judge; chained, ≤4 GPUs at a time | **done**: single agent **48%** (2.65 h), swarm **43%** (10.1 h; 80 of 100 forced at T). See "ArcticSwarm (run as1)". |

**Results (`bcp_u100_s42_r6`, 100 questions, 4× L40S per model, full table in `report.md`):**

| | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| Accuracy (pass@1) / evidence recall | 25.0% / 50.4% | 34.0% / 50.7% |
| Gave a final answer / correct | 29 / 25 | 40 / 34 |
| Ended at the 20-call cap / last call cut off at 10,000 tokens | 56 / 15 | 49 / 11 |
| Questions in flight (from KV capacity) | 48 | 33 |
| Answering wall time (warm services) | 694 s | 897 s (99 questions; question 873 retried separately, 62 s) |
| Startup: job start to services ready | 112 s | 115 s |
| Judge: engine startup / grading | 94 s / 13 s | 227 s / 15 s |
| GPU-seconds per question (answering) | 27.7 | 36.2 |
| Input / generated tokens per question | 439K (88% cached) / 4.9K | 419K (88% cached) / 4.3K |

Main finding: with Qwen-Agent's 20-call limit, most failures are trajectories that keep searching and never answer. When the models do answer, they are right 85–86% of the time. A larger call budget is the obvious next experiment.

(Corrected 2026-11-30: this table first listed 59 / 52 questions as "hit the 20-call limit". That count included questions that answered on their 20th call, and it left out questions whose last call was cut off at 10,000 tokens. The row now shows end reasons, which add up to 100 per model.)

## Run r7: 20 vs 100 model calls

**Audit of r6** (`tools/score.py`, which scores out of the 100 manifest IDs).
- Every ID has exactly one end reason:
  - 4B: 29 final answers, 56 hit the call cap, 15 had their last call cut off at 10,000 tokens.
  - 9B: 40, 49 and 11.
- The judge saw every final answer exactly as saved. There were no judge failures and no lost judgments.
- The pinned writer (`qwen_client._persist_response`) has a bug: a message that carries both reasoning and answer text is recorded as reasoning only, yet marked `completed`, so the evaluator judges an empty answer. Our runs were not affected. With function calling on, Qwen-Agent's postprocessing (`nous_fncall_prompt.py:126`) already splits reasoning into its own message before the writer sees it. So r6 scores stand as reported.

**Runner changes (`runner/run_answers.py`).** Qwen-Agent and BrowseComp-Plus run unmodified, with the same two hooks as r6: the OpenAI client and the tool call. Changes:
- **Call cap:** set through Qwen-Agent's own `QWEN_AGENT_MAX_LLM_CALL_PER_RUN`. The driver refuses to start if it differs from `--max-llm-calls`.
- **Writer:** messages are split into reasoning and answer before the upstream writer runs. Each record notes whether the unfixed writer would have differed.
- **Raw responses:** every attempt's raw response is saved to `raw/run_<qid>.a<N>.json.gz`, including each call's streamed reasoning and answer text.
- **End reasons:** every attempt gets an `end_reason`, one of `final_answer`, `call_cap`, `output_truncated`, `no_answer`, `server_context_error`, `client_context_error`, `tool_error`, `infra_error` or `agent_error`. Model calls and search calls are counted separately.
- **History truncation:** recorded per call from the outgoing request: whether the question is intact, and how many tool results were sent shortened.
- **Tools:** the driver refuses to start unless `search` is the only registered tool.
- **Judge (`runner/judge.py`):** one engine judges every condition. Any completed answer without a parsed verdict is re-judged, up to 2 times.

**Mock preflight** (`tools/preflight_mock.sh`, CPU-only, scripted LLM and retriever): 21/21 checks pass. They cover:
- the registered tool, and each search result reaching its own conversation (about 500 call/result pairs over 4 driver processes);
- exact stops at 100 and at 7 model calls, with calls and searches counted separately;
- every end reason;
- the writer bug reproduced on the pinned writer and fixed in ours, with reasoning-plus-answer messages reaching the judge intact;
- judge reconciliation after an injected batch failure and an unparsable verdict.

**What the unmodified client does beyond about 20 searches.** Qwen-Agent 0.0.27 caps input at 58,000 tokens, counted on message text only:
- Reasoning isn't counted, but it is resent in full (about 14K tokens by call 60 in the mock).
- Once the budget is spent, every older tool result is cut to the same leftover size, without charging it, so the prompt keeps growing.
- In the mock, with search results about 70% of real size, truncation began at call 30 and prompts passed 121,072 tokens at calls 73–81. That is our 131,072-token server window minus the 10,000-token output reservation, so vLLM rejects the request (`server_context_error`).
- The question itself stayed intact.
- Expect real trajectories that keep searching to start truncating around call 21 and to end with a server context error before reaching 100 calls.
- After truncation starts, older tool results change length on every call, so little of the prompt is reused from the prefix cache.

These are properties of the official client at this budget; they are recorded, not changed.

**Design.** One job per model, run with the same deployment as r6 (4× L40S, 3 vLLM servers, 2 retrievers, 4 driver processes) and the same questions in flight (4B 48, 9B 33). Order:
1. Start the services once.
2. Run the 20-call condition (`c20/`).
3. Run the 100-call condition (`c100/`).

The vLLM prefix cache is reset before each condition. `c20` repeats r6's setting with the corrected runner, so `c20` and `c100` compare like with like. r6 becomes a pilot and a second sample of the 20-call setting. Scoring: `score.py run <model>/cN --manifest …`, then `score.py table` across conditions.

Preflight findings, 2026-11-30:
- **CUDA:** vLLM 0.32.0+cu129 runs on driver 570.
- **Flags:** `--language-model-only`, `--enable-prompt-tokens-details` and the `qwen3` reasoning parser are accepted.
- **Reasoning:** comes back in its own field (vLLM reports reasoning tokens).
- **Search:** each call returns 5 documents in about 0.3 s.
- **Prefix caching:** works; for example, 42,240 of 45,366 input tokens were cached on one call.
- **Judge:** the Qwen3-32B engine (TP 4, vLLM 0.9.0.1) starts in 236 s and the evaluator writes all outputs.
- **Startup:** a vLLM server takes about 4.5 min on first start (`torch.compile`), and the retriever about 45 s.
- **All 6 preflight trajectories (both models) used all 20 LLM calls on searches without giving a final answer.** The reasoning is coherent; the models keep searching instead of answering. Under the spec these count as unsuccessful, so accuracy at this call budget may be near zero. The timing data is unaffected.
- **GPU cap:** a labmate held 1–2 of the account's 8 GPUs, so the 9B preflight ran on 3 GPUs and the measured runs run one after another, each on 4 GPUs.

**Serial bottlenecks found and removed (2026-11-30).** With 100 questions in flight, the first attempts were limited by the harness, not the models: the vLLM servers ran only 3–17 requests each. Each fix was measured before moving on.

| Attempt | Bottleneck (measured) | Fix | Median search wait |
|---|---|---|---|
| first | FastMCP 2.9.2 runs the synchronous upstream `search` tool inline on its event loop, so searches run one at a time | run tool calls in a pool of 8 threads | 11 s |
| r2 | faiss-cpu `IndexFlatIP.search`: 105 ms per query, holding the interpreter lock (2 threads: 1.16× speedup) | the same exact inner-product top-5 over the same fp32 vectors on the retriever GPU (TF32 off, ~1 ms) | 9 s |
| r3 | snippet tokenization: upstream tokenizes each whole returned document (p95 80K characters, up to 10M) to keep the first 512 tokens; ~50 ms per search, mostly holding the lock (1.31×) | truncate inside the Rust tokenizer, which releases the lock; same check-slice-decode logic | 17.6 s (queueing) |
| r4 | one Python process per retriever and one driver process for 100 streaming trajectories. The driver hit 133% CPU while the retrievers sat idle; most of the "search wait" was the MCP event loop starving inside the driver. | 2 retriever processes on GPU 0, and 4 driver processes (25 trajectories each); workers pinned evenly to servers and retrievers | 5.1 s |
| r5 | the harness is no longer limiting, but **100 in flight overflows the KV cache**: 33 trajectories × 45–58K tokens per GPU against 973K tokens of KV. Cached prefixes are evicted between turns, so the cached share fell from 33% to 0% and LLM calls went from 9 s to 80 s. | questions in flight = floor(KV tokens ÷ 60K) per server (4B: 16 × 3 = 48), computed from the vLLM startup log | 0.27 s |
| **r6** | none: 78–91% of prompt tokens cached, no preemptions, KV 53–67%, LLM calls p50 7 s | — | **0.20 s** |

**How the retriever changes are checked.** All three fixes live in `runner/retriever_server.py`, which runs the upstream `searcher/mcp_server.py` unchanged apart from the patched internals.
- At startup, a self-test compares snippets from the original and the fast tokenization paths. It passed on the 200 longest plus 300 random corpus documents (500/500, including a 10M-character document); later runs re-check 3 + 300.
- Before every measured run, `tools/check_retrieval.py` replays 300 queries recorded from the stock server, 32 at a time, on each retriever. The run aborts unless at least 98% return the same top-5 document IDs in the same order. Every attempt so far scored 300/300. The results are in `retrieval_check_<port>.json`.

**Shutdown fix.** The first cancellations didn't copy results home, for two reasons:
- Qwen-Agent's MCP manager installs its own SIGTERM handler in the driver; the driver now restores the default.
- The sbatch wrapper shell died before `answer.sh`'s cleanup trap ran; the wrappers now `exec` the script and request a warning signal before the time limit.

Earlier partial runs were archived by hand from scratch.

Setup notes, 2026-11-30:
- **Packages download slowly.** Pulls from PyPI, PyTorch and GitHub to compute nodes ran at about 3 MB/s in total, which is why setup took 2 h 15 min. Hugging Face (Xet) ran at 45–50 MiB/s.
- **Models came from a one-off prefetch.** CPU-only jobs downloaded them while setup ran: per node, 4B took about 3 min, 9B 6 min, the embedding model 5 min, and Qwen3-32B 20 min. That is why the staging ledgers show about 1 s for the models.
- **Scratch use per node:**
  - node07: about 145 GB (114 GB HF cache, 1.6 GB index, 2 GB decrypted data, 27 GB uv cache)
  - node08: about 116 GB


## Run r7 results

All 100 IDs are accounted for in every run. No judge failures, no consistency issues. The unfixed writer would not have changed any record. Full table: `results/bcp_u100_s42_r7/compare.md`. One record per question: `<model>/cN/outcomes.jsonl`.

| | 4B r6 (pilot) | 4B, 20 calls | 4B, 100 calls | 9B r6 (pilot) | 9B, 20 calls | 9B, 100 calls |
|---|---|---|---|---|---|---|
| **pass@1 (of 100)** | 25% | 29% | **32%** | 34% | 34% | **42%** |
| Final-answer rate | 29% | 34% | 43% | 40% | 45% | 73% |
| Accuracy when answered | 86% | 85% | 74% | 85% | 76% | 58% |
| Ended at the call cap | 56 | 49 | 7 | 49 | 38 | 1 |
| Last call cut off at 10,000 tokens | 15 | 17 | 37 | 11 | 16 | 20 |
| Server context error (prompt over 131,072) | 0 | 0 | 13 | 0 | 0 | 6 |
| Qwen-Agent parser crash (q324) | 0 | 0 | 0 | 0 | 1 | 0 |
| Model calls / question (mean) | 16.8 | 16.4 | 31.7 | 16.3 | 15.7 | 21.5 |
| Searches / question (mean) | 16.4 | 15.9 | 30.7 | 15.8 | 16.3 | 20.8 |
| Generated tokens / question (mean) | 4.9K | 4.9K | 10.7K | 4.2K | 4.9K | 8.0K |
| Input tokens / question (mean) | 439K | 421K | 1,678K | 420K | 409K | 838K |
| Evidence recall (mean) | 50.4% | 47.8% | 50.4% | 50.7% | 48.0% | 49.5% |
| Answering wall time | 694 s | 766 s | **6,352 s** | 897 s | 1,177 s¹ | **6,048 s** |

¹ Includes a dropped MCP search on q1048: the 300 s timeout fired and the question was rerun.

**Findings.**
- **The gains are within run-to-run noise.** Two runs of the 20-call setting disagree on 18 questions (4B) and 20 questions (9B). Comparing the same questions at 20 vs 100 calls (exact McNemar test):
  - 4B: 10 correct only at 100 calls, 7 only at 20 (p = 0.63).
  - 9B: 18 vs 10 (p = 0.19).
  - At n = 100 a single run's pass@1 has a 95% interval of about ±9 points.
- **Answers that need the extra budget are much less accurate:**
  - After call 20: 4B 8 of 14 correct (57%); 9B 9 of 31 (29%).
  - Within 20 calls: about 80%.
  - About half of the "gained" questions answered within 20 calls even in the 100-call run (4B 5 of 10, 9B 11 of 18). That part of the gain is sampling variation, not budget.
- **More searching does not find more evidence:** the 4B doubled its searches and evidence recall stayed about 50%.
- **The official client degrades past about 20 searches.** Per the CPU replay (`tools/replay_trimming.py`, which agrees 100% with the live per-call record):
  - Qwen-Agent's trimming starts at call 22 (median).
  - The first user message is cut in 399 calls (4B, 22 questions) and 41 calls (9B, 14 questions); in 3 calls (4B) it is empty.
  - Output cut-offs at 10,000 tokens rise from 0.5–1% of calls with untrimmed history to 2.7–5.6% with trimmed history.
  - 19 trajectories ended with prompts over 131,072 tokens.
- **Cost:** wall time ×8.3 (4B) and ×5.1 (9B); input tokens ×4.0 and ×2.0. Once trimming starts, prefix-cache reuse drops to about 1% (4B), so calls take about 60 s.
- **A 50-call cap would not help** (the first N calls of a 100-call trajectory are what an N-call run does): no question was answered after call 40 in either model, so pass@1 at caps 40, 50 and 100 is identical (4B 32, 9B 42). Every question whose first user message got cut was already cut by call 50, and the 4B's slowest question ended at call 28.

## Run r8: no trimming, forced final answer at 75K tokens

**Why.** In r7 at 100 calls, Qwen-Agent's trimming (1) cut the question and answer-format instructions, (2) leaked past the server window (19 context errors) and (3) changed the prompt start on every call, so the prefix cache stopped working. No published setup does (1).

**What others do** (2026-11-30 survey):
- simple-evals `browsecomp_eval.py` has no agent loop: one prompt to a browsing model, then grading.
- BrowseComp-Plus's Tongyi client (`search_agent/tongyi_utils/react_agent.py`): 100 calls, 10,000 output tokens per call. It switches Qwen-Agent's trimming off (`max_input_tokens: 320000`) and keeps the full history. Once the conversation passes 108K tokens, it replaces the newest search result with an instruction to stop searching and answer, and makes one more call. There is no forced answer at the call cap. The OpenAI and gpt-oss clients use the API's `truncation: "auto"`; the GLM client has no context handling.
- i-DeepSearch observation masking (arXiv 2606.00408): Qwen3.5-4B and 9B with Qwen3-Embedding-8B on BrowseComp-Plus. It keeps the question, all reasoning and all calls, and replaces results older than the last 5 searches with a placeholder. No management → masking: 4B 41.9 → 47.7, 9B 46.1 → 55.7. Their setup is more generous: top-15 results, an open-document tool, 500 turns, 8,192 output tokens per call.
- IterResearch (2511.07327) rebuilds each round from the question, a report the model rewrites, and the last result. Quest (2605.24218) condenses the history with a separate model. Context Language Models (2609.37725) let the model edit its own context; their strongest baseline summarizes at 75% of a 32K window.
- None of these cuts the question.

**Design.**
- Same deployment, questions, retriever and prompt as r7. The cap stays at 100 model calls (it is not expected to bind).
- **Trimming off:** set through Qwen-Agent's own setting, `QWEN_AGENT_DEFAULT_MAX_INPUT_TOKENS=0`, which makes `chat()` skip `_truncate_input_messages_roughly`. The driver refuses `--force-answer-tokens` while trimming is on.
- **Forced answer at 75,000 tokens:**
  - After each completed search step, the driver estimates the next prompt: the last call's server-counted prompt and output, plus the new results.
  - At ≥ 75,000 it stops Qwen-Agent's loop and makes the next call itself through the agent's own `_call_llm`, with the same system prompt and tools.
  - **From r10, as in the Tongyi client:** the Tongyi instruction, followed by the task's own answer format, replaces the newest search result as a user message. The model sees its last search request, then the instruction. Only that one result is left out; the question and every earlier result are sent unchanged. As a user turn, the chat template drops earlier reasoning from that one prompt, so the server re-reads it once per forced question.
  - Earlier attempts, both stopped: r8 appended the instruction inside the newest search result (the 4B ignored it in 4 of 5 cases); r9 added it as a user message after that result (ignored in 9 of 14). The user chose (2026-11-30) to follow the Tongyi procedure exactly and report non-compliance as it falls, rather than change the forced call (e.g. not offering the tool).
  - The trajectory file and `raw/` keep the withheld result (the search ran and returned it; the Tongyi client also counts its docids), so evidence recall counts it. The per-question record has `forced_withheld_results` and `forced_withheld_tokens`; the per-call history record counts it as withheld, not as trimming.
  - A tool call in the reply is not executed. End reasons: `forced_answer` and `forced_no_answer`. The official writer skips the user message, so the instruction shows in `raw/` and the per-question record, not in the trajectory file.
- **Questions in flight:** sized for 85K tokens per conversation (75K + output), which gives 4B 11 × 3 = 33 and 9B 8 × 3 = 24.
- **GPUs:** one model at a time (user's 4-GPU limit, 2026-11-30).

**Mock preflight** (job 77374, 32/32). Beyond r7's checks:
- the forced answer fires on the first call whose prompt reaches the limit, and the estimate is within 1% of what was sent;
- the forced request equals the previous request plus the newest step, unchanged;
- a search requested after the instruction is not run;
- an ignored instruction and a cut-off forced reply are recorded as `forced_no_answer`;
- a conversation past 58K tokens reaches the model whole with trimming off;
- the refusal works;
- the scorer counts forced answers separately.

**Expected (replay of r7's 100-call trajectories at 75K):**
- 4B: 33 questions answer before the limit, 43 are forced.
- 9B: 62 answer before the limit, 23 are forced.
- 25–50 min of answering per model.

## Run r10 results

Same deployment, questions, prompt and judge as r7; 100-call cap; Qwen-Agent trimming off; at 75K tokens the newest search result is replaced by the Tongyi instruction (as the Tongyi client does). Full table: `results/bcp_u100_s42_r10/compare.md` (with r7's 20- and 100-call conditions).

| | 4B r7 c20 | 4B r7 c100 (trimming) | **4B r10** | 9B r7 c20 | 9B r7 c100 (trimming) | **9B r10** |
|---|---|---|---|---|---|---|
| pass@1 (of 100) | 29% | 32% | **34%** | 34% | 42% | **42%** |
| Answered on its own: n (correct) | 34 (29) | 43 (32) | 36 (32) | 45 (34) | 73 (42) | 60 (39) |
| Forced: n / answered / correct | – | – | 45 / 14 / 2 | – | – | 22 / 21 / 3 |
| Last call cut off at 10,000 tokens | 17 | 37 | 19 | 16 | 20 | 18 |
| Questions whose prompt lost the full question | 0 | 25 | **0** | 2 | 14 | **0** |
| Server context errors | 0 | 13 | 0 | 0 | 6 | 0 |
| Input tokens / question | 421K | 1,678K | 679K | 409K | 838K | 548K |
| Answering wall time | 766 s | 6,352 s | **1,295 s** | 1,177 s | 6,048 s | **1,557 s**¹ |

¹ node07 (r7's 9B ran on node08). Includes two searches that hung for 300 s (MCP transport) on q221 and q330; both were retried and finished.

**Findings.**
- No question was cut and no prompt exceeded the window in either model; every forced call withheld only the newest step's results.
- Wall time is 4–5× lower than the trimmed 100-call runs, because the prefix cache keeps working without trimming.
- pass@1 matches or beats the trimmed 100-call runs, but all differences are within run-to-run noise (about ±9 points at n = 100).
- **The 4B mostly ignores the instruction** (searched again in 24 of 45 forced calls; 7 more were cut off at 10,000 tokens). **The 9B follows it** (21 of 22 answered).
- **Forced answers are rarely right:** 2 of 14 (4B) and 3 of 21 (9B). Nearly all correct answers come from questions the model finished on its own (4B 32 of 34, 9B 39 of 42).

## Run r11: r10 plus get_document (9B)

**Why.** r10 and i-DeepSearch differ in tools (i-DeepSearch can open and scroll any page; r10 sees only the first 512 tokens of each of the top 5 hits), result format, masking and budget. r11 adds only the page-reading tool to r10, using BrowseComp-Plus's own option, to measure what reading documents is worth without masking.

**Setup.** Everything as r10 (Qwen-Agent client, 100-call cap, trimming off, forced answer at 75,000 tokens by the Tongyi procedure, same sampling, services and in-flight sizing), plus:
- The retriever is started with upstream's `--get-document`, which registers `get_document(docid)`: the document's full text, not cut (upstream `faiss_searcher.get_document`).
- The prompt is upstream's `QUERY_TEMPLATE`. It differs from r10's `QUERY_TEMPLATE_NO_GET_DOCUMENT` only in its first sentence, which names both tools; the answer format is identical. The driver refuses to start unless exactly `search` and `get_document` are registered.
- A `get_document` result counts toward the 75K limit like a search result. Among the documents r10's 9B searches returned (8,940 results), the median is 8.8K characters (about 2K tokens), p90 48K, 3.1% are over 100K and 1.0% over 300K characters (about 75K tokens, which triggers the forced answer straight away, with that document withheld).
- Evidence recall stays comparable with r10: the upstream writer collects docids from search results only.
- Condition directory `c100_f75k_doc`.

## Run r11 results

Full table: `results/bcp_u100_s42_r11/compare.md` (9B: r7 20 calls, r10, r11, i-DeepSearch).

| | 9B r10 | **9B r11** (r10 + get_document) | 9B i-DeepSearch |
|---|---|---|---|
| pass@1 (of 100) | 42% | **47%** | 50% |
| Answered (on its own + forced) | 81 (60 + 21) | 79 (40 + 39) | 100 |
| Accuracy when answered on its own | 65.0% | 92.5% | 50.0% |
| Forced answers: n, accuracy | 22, 14% | 40, 26% | – |
| Reply cut at 10,000 tokens | 18 | 20 | 0 |
| Model calls / searches / document reads per question | 18.3 / 17.8 / 0 | 18.2 / 17.9 / 1.1 | 54.9 / 45.9 / 14.7 |
| Largest prompt (p50) | 57K | 65K | 22K |
| Evidence recall (search results only) | 51.5% | 48.3% | 66.9% |
| Questions in flight | 21 | 24 | 39 |
| Answering wall time | 1,557 s | 1,579 s | 3,290 s |

- **Paired (exact McNemar)**: vs r10 47 vs 42, 11 only r11 right, 6 only r10 right, p = 0.33 (not significant); vs i-DeepSearch 47 vs 50, 11 / 14, p = 0.69; vs r7 c20 47 vs 34, p = 0.024.
- **The model reads few documents**: 1.1 per question (p90 3, max 5), 112 in all; 56 questions used it. Those 56 had 41 correct, the other 44 had 6 correct; this is selection (it fetches a page once it has a likely candidate), not proof that reading caused the answers.
- **Documents fill the 75K budget sooner**: largest prompt p50 65K vs 57K, and 40 questions were forced to answer (r10: 22). Twice the newest result withheld at the forced call was a long document (over 10K tokens).
- **Cost is r10's**: 1,579 s vs 1,557 s, about half of i-DeepSearch's 3,290 s.
- Run health: all 100 answered or accounted; no history truncation, the question intact in every request; one `get_document` request lost by the MCP SSE client ("Error in post_writer", as once in r7), timed out after 300 s and the question re-run (`infra_retries` 1).

## i-DeepSearch: observation masking (run ids1)

**What it is.** i-DeepSearch (arXiv 2606.00408, `github.com/i-DeepSearch/observation-masking`) is a different agent from the BrowseComp-Plus Qwen client: its own loop and system prompt, Qwen3.5's native tool-call template, and browser tools (`search` top-15 with 180-character highlighted snippets, `open` reading a document about 1K tokens at a time, `find`). Context handling is observation masking: before each call, results of browser calls older than the last 4 search turns are replaced by a one-line placeholder (`[Auto-archived browser result] tool=... | args: ...`). The question, all reasoning and every tool call stay. Results over 12,000 characters are cut in the working context only.

**Decided with the user (2026-11-30).** Masking only (no no-masking baseline for now); our 100 questions; our Qwen3-32B judge (theirs is gpt-5-mini); their settings otherwise; server layout chosen for speed on 4 GPUs, not to match r7/r10.

| Setting | Value |
|---|---|
| Code | their `deploy_agent.py` and search service at `d60fff4`, unmodified; tevatron pinned at `ed813de` (their setup.sh clones HEAD) |
| Masking window | 4 (their default) |
| Round limit | 500 (fixed in their code) |
| Output per call | 8,192 tokens |
| Sampling | temperature 1.0; nothing else set (Qwen3.5 ships no generation config, so vLLM samples the full distribution) |
| Parallel tool calls | on |
| Retriever | their service, dense mode: Qwen3-Embedding-8B over our staged FAISS shards and corpus |
| Serving | vLLM 0.32 (ours), 131,072-token window; GPU 0: search service + vLLM at 0.55 memory; GPUs 1–3: vLLM at 0.92 |
| In flight | per server floor(KV / 50K tokens); their launcher splits questions evenly per worker, so each server URL is listed in proportion to its capacity |
| Judge | Qwen3-32B via `runner/judge.sh`, after `ideepsearch/convert.py` writes BrowseComp-Plus trajectories |

**Their published results on our 100 questions** (their logs on Hugging Face, gpt-5-mini judge): 4B 44 without masking, 43 with; 9B 45 and 53. Their trajectories run long: 4B with masking averages 96 rounds (p90 175), 27K output tokens per question; 9B 51 rounds, 15K. Their logs come from an earlier version of the code (a "notes" mechanism and another placeholder text), so our run uses newer code than their numbers.

**Records.** `convert.py` replays their own masking function over each full conversation and must reproduce the archived set of the context actually sent (`masking_replay_matches`); it also records per call how many results were masked and whether the question was sent intact. End reasons: `final_answer` (their answer check), `call_cap` (500 rounds), `agent_error` (5 failed attempts). A reply cut at 8,192 tokens does not end their loop; it is counted per call.

## i-DeepSearch results (run ids1)

Full table: `results/bcp_u100_s42_ids1/compare.md` (with r7's 20-call and r10's forced-answer conditions).

| | 4B r7 c20 | 4B r10 | **4B i-DeepSearch** | 9B r7 c20 | 9B r10 | **9B i-DeepSearch** |
|---|---|---|---|---|---|---|
| pass@1 (of 100) | 29% | 34% | **49%** | 34% | 42% | **50%** |
| Answered | 34 | 50 | 100 | 45 | 81 | 100 |
| Model calls / searches per question | 16 / 16 | 20 / 19 | 86 / 58 | 16 / 16 | 18 / 18 | 55 / 46 |
| Generated tokens / question (vLLM server count) | 4.9K | 6.8K | 21.5K | 4.9K | 6.0K | 15.2K |
| Largest prompt (p50, max) | 52K, 62K | 68K, 75K | 32K, 93K | 54K, 77K | 57K, 75K | 22K, 65K |
| Evidence recall | 48% | 48% | 72% | 48% | 52% | 67% |
| Questions whose prompt lost the question | 0 | 0 | 0 | 2 | 0 | 0 |
| Answering wall time | 766 s | 1,295 s | 2,953 s | 1,177 s | 1,557 s | 3,290 s |

Serving: 4B 56 in flight (GPU 0's server 449K KV tokens, the others 973K); 9B 39 in flight (GPU 0's server 157K, the others 681K). Every question ended with an answer, no reply hit 8,192 tokens, the masking replay reproduced the context sent for all 200 questions, and the question was intact in every call. One 4B question ran 457 of the 500 rounds.

**Findings.**
- **The 4B gain is beyond noise** (paired, exact McNemar): 49 vs r10's 34 (23 only i-DeepSearch right, 8 only r10; p = 0.011), vs r7 c20 29 (p = 0.0008), vs r7 c100 32 (p = 0.003).
- **The 9B gain over r10 is not significant**: 50 vs 42 (21 vs 13; p = 0.23); vs r7 c20 34 it is (p = 0.007).
- **Under i-DeepSearch the 4B matches the 9B** (49 vs 50; 9 and 10 discordant).
- Their agent finds much more evidence (recall 67–72% vs ~48–52%) with 2.6–3× the searches (4B 58 vs 19.6, 9B 46 vs 17.8) plus `open` (27 and 15 per question; r7/r10 had search only), and always answers.
- Cost: 2.3× (4B) and 2.1× (9B) r10's wall time, 3.2× and 2.5× the generated tokens. Token counts are vLLM's server counters: their client re-encodes each streamed text chunk separately (`utils/openai_generator.py:352`), which counts about 1.8× too many output tokens, so `completion_tokens` in our converted `calls.jsonl`/`summary.json` is inflated. Zero calls reaching 8,192 is still right, because the client count is an overcount.
- Why the wall time is longer (4B, 9B vs r10): the wall time is close to the slowest question (2,751 s of 2,953 s; 2,492 s of 3,290 s), and the slowest questions make 150–190 calls one after another at about 14 s each (r10 stops near 25 calls; its slowest took 797 s and 761 s). The GPUs also had more to compute: 8,566 and 5,488 calls (r10 2,033 and 1,843), 53.4M and 37.1M prompt tokens actually computed (r10 9.4M and 7.4M), because the prefix-cache hit rate drops to 73% and 63% (r10 86%) when masking replaces an old result and every token after it has to be recomputed. Concurrency is not the cause: i-DeepSearch ran more questions at once than r10 (56 and 39 vs 33 and 21; an earlier note here said 132 and 84, which summed the same total over r10's 4 driver processes). Search is not the bottleneck: 97–98% of each question's time is spent waiting on the model.
- Their own published masked runs on these 100 questions (gpt-5-mini judge, older code): 4B 43, 9B 53.
- Not separated yet: how much comes from masking itself versus their agent (tools, prompt, native tool format, sampling). Their no-masking baseline would separate it (deferred by the user).

## ArcticSwarm (run as1)

**What it is.** ArcticSwarm (Snowflake, arXiv 2609.01870, `github.com/Snowflake-AI-Research/ArcticSwarm`): an orchestrator posts tasks to a gated bulletin board; browsing subagents research in isolation (they may post but not read during search), then review each other (`Challenge` / `Alternative` / `Verified` verdicts); a commit gate holds the report until a dedicated and a builder reviewer have reviewed and an alternative-hypothesis task has run. Their single-agent baseline (`swarm.enabled: false`) is one browsing agent with the same tools and limits.

**Their open-weights result (paper, all 830 questions, GPT-4.1 judge):** Qwen3.5-27B (Qwen3.5 has no 32B) for every role on one 8×H200 node: single agent **48.4%**, swarm **82.6%**. The swarm costs 24.9M tokens and a median 104 min per question (Table 21); one single-agent run about 1.2M tokens.

**Decided with the user (2026-12-03).** Qwen3.5-9B; our 100 questions; Qwen3-32B judge (as every earlier run; theirs is GPT-4.1); retrieval: local, Qwen3-Embedding-8B (no Snowflake account; the paper uses Cortex Search: BM25 + Arctic Embed L v2.0 + reranker); the paper's Qwen configuration, tried on 10 swarm questions first and reduced only if the full swarm would exceed 13 hours; single agent at most 4 hours.

| Setting | Value | Source |
|---|---|---|
| Code | their `5f364e2` + `arcticswarm/patches/0001-local-backend-http-retriever.patch` (one class in `corpus_retriever.py`; `check_tree.sh` refuses any other difference) | their `local` backend is documented as a template to replace with your own search service; there is no plugin hook |
| Configs | their `conf/bench/browsecomp_plus_qwen.yaml` (+ their `browsecomp_plus_qwen_single_agent.yaml`) + ours: `conf/qwen35_9b_bcp.yaml`, `conf/{single_agent,swarm}.yaml`, and for the swarm run `conf/swarm_budget.yaml` (extra layers go after `--` in `answer.sh`) | ours copies the baseline their `browsecomp_plus_qwen_force_isolation.yaml` spells out ("everything else held constant") |
| Model, sampling | Qwen3.5-9B, thinking on; temperature 0.6, top-p 0.95, top-k 20, server seed 0; scorer and compactor calls with thinking off (their code) | Table 27, App. G.1 |
| Per call | 16,384 output tokens; 120 s timeout (streaming: per read). Swarm run: 1,800 s (`swarm_budget.yaml`): on a local server a slow call is queued, and a retry after 120 s discards its prefill; their compaction call is not streamed and often exceeds 120 s here. The single agent saw no timeouts at 120 s | Table 27, their Qwen configs |
| Context | 262,144 window; compaction cascade at 180K (cut tool results to 2K chars → structured summary → split-and-merge → drop the oldest two-thirds → keep the last reply); one fetch shows ≤5K tokens; page compactor off; repeated searches collapsed. **A compaction replaces the agent's whole history, question included, with the model's summary** (their prompt asks it to restate the question; the verbatim text is gone). Run as published, unpatched; `convert.py` records per question the compactions and whether the top-level agent still holds the verbatim question at the end | Table 27, App. G.4; `context_management.py` |
| Limits | 1,200 orchestrator turns, 200 per subagent, up to 16 subagents per question | §4, Table 12 |
| Budget per question T | swarm run 3,000 s (`swarm_budget.yaml`; the pilot at the paper's 20,000 s could not fit 13 h, see Progress); swarm: subagents wrap up at 0.9T, report requested at T, built from the board at T+200 s, hard stop T+300 s. Single agent 9,000 s (their shipped yaml), to stay under 4 h; the single agent has no staged wrap-up, so a question reaching T ends unanswered | App. G.3; `eval/runner.py` |
| Tools | `web_search` (count chosen by the model, default 10; previews ≤2,000 chars); `web_fetch` takes a query and returns the top document(s) in full | their corpus tools |
| Retrieval | `arcticswarm/retriever.py`: upstream BrowseComp-Plus `FaissSearcher` (Qwen3-Embedding-8B, same index and query prefix as r10/r11), search snippet = upstream's first 512 tokens; logs every request with document IDs | ours |
| Serving | GPU 0 retriever; GPUs 1–3 one vLLM 0.32 server each with App. G.2's flags (FlashInfer, prefix caching, async scheduling, qwen3 / qwen3_xml parsers) and an **fp8 KV cache** (their README launch): a bf16 cache holds ~0.7M tokens per L40S, room for only 1–2 swarm questions per server. FlashInfer builds its kernels at start-up with the toolkit in `CUDA_HOME`; `env.sh` pins `/usr/local/cuda-12` because node09's `/usr/local/cuda` is 13.5, newer than its driver runs (first smoke test failed with `cudaErrorInsufficientDriver`). Each job is one condition with its own directory (services, logs, timeline) | App. G.2, README |
| In flight | single agent 10 on one server (2 GPUs; account cap); swarm pilot 4 on one server; swarm run 9 = 3 per server on 3 servers (4 saturated a server). Their pool pins each question to one server (least-connections), which keeps its prefix cache | |
| Judge | their per-question judge pointed at a closed port (unused); `runner/judge.sh` (Qwen3-32B) on `trajectories/` from `convert.py` | |
| Records | `convert.py`: BrowseComp-Plus trajectories (graded text = their final report), `questions.jsonl` with their per-question totals (calls, tokens, peak prompt, compactions, subagents; they keep no per-call log), `tools.jsonl` from every agent's messages, `retrieved_docids` from their per-question search/fetch logs joined with our retriever's log. End reasons: `final_answer`, `forced_answer` / `forced_no_answer` (swarm reached T), `time_limit` (single agent reached T), `agent_error`, `no_answer` | ours |
| Not reproduced | 830 questions, Cortex retrieval, GPT-4.1 judge, 27B, timeout reruns (single pass) | |

**Time limits.** Single agent: about 1.2M tokens per question, close to ids1's load (55 min), so 1–2 h expected; the 9,000 s budget bounds the tail (24 in flight: all 100 started within ~1.5 h). Swarm: run the first 10 manifest questions with T = 20,000 s (≤5.6 h). Projected time for 100 at 10 in flight ≈ 10 × the pilot's mean question time + the slowest question. If ≤12 h: run positions 10–99 with the identical setup and merge with the pilot. Otherwise lower T until the projection fits (the pilot's per-call timestamps show how far each question had got by any time), run all 100, and keep the pilot as the paper-configuration reference. Halve the turn caps only if T would fall below about 1 hour; keep 16 subagents (their ablation: 8 subagents cost 3.3 points and 1.49× the tokens). The Slurm limit (13 h) is the backstop.

**Progress (2026-12-03, overnight).**
- node08's GPUs were taken by another job until 2026-12-04 ~12:00, so everything moved to node09 (assets staged and env built there, CPU-only; env also being built on node07 as a fallback).
- Smoke 1 failed: FlashInfer compiled with node09's CUDA 13.5 → `env.sh` pins `CUDA_HOME=/usr/local/cuda-12`.
- Smoke 2 failed: their CLI requires an Anthropic key even with every call on vLLM → `settings.json` gets a placeholder key, and both closed-model endpoints point at a closed local port (nothing can leave the node). Their router swaps in the vLLM endpoint only for a `base_url` containing "anthropic", so it is `http://127.0.0.1:9/anthropic`; a bare closed-port URL had sent the source scorer's Qwen calls to the closed port.
- The account's 8-GPU cap was nearly used by other members, so the smoke tests ran on 2 GPUs (retriever + one vLLM server).
- Swarm smoke (1 question, T = 1,200 s): 4 subagents, 11 board messages; wrap-up at 0.9T, soft deadline at T, forced report from the board at T+200 s → `forced_answer` (1,505 s). Their per-question tokens miss auxiliary calls (34,864 output reported vs 88,215 generated per vLLM; 58 steps vs 124 requests), so condition totals come from vLLM's counters (`summary.json` → `vllm_server_totals`). Alone on one server, the orchestrator reasoned for 9 min (one sequence, 43 tok/s) before its first subagent.
- Single agent launched 2026-12-03 05:00 on 2 GPUs (one vLLM server, 10 in flight, ≤4 h; job 78382), because the account cap left only 2 free; from the smoke cost (~10 calls, 1–5 min per question) one server needs ~1–1.5 h. Answers do not depend on the server count. Judge (78384) chained on the same 2 GPUs (TP 2; the official judge samples at temperature 0.7, so TP 2 vs 4 is immaterial). 20 min in: 17/100 done → ~2 h in all.
- **First attempts crashed (05:32): vLLM CUDA out of memory.** At `--gpu-memory-utilization 0.95` with the paper's 16,384-token batches, prefill needed 0.4–0.8 GB buffers beyond vLLM's start-up profile; the single agent's engine died after 29 questions and their runner then recorded the other 71 as connection errors within minutes; the pilot was showing the same warnings and was stopped. Both moved to `results/aborted/` (`*_oom`). Fix: 0.88 (earlier runs used 0.92 with half the batch), and `answer.sh` now stops the agent when a server dies (process gone or `/health` failing 3 times). Relaunched 05:50: single agent 78389 → judge 78390 (node09), pilot 78391 (node07), same settings otherwise.
- Swarm pilot first launched 2026-12-03 05:27 on node07, 2 GPUs (one server), first 10 manifest questions, paper values (T = 20,000 s), 4 in flight (job 78385) — alongside the single agent, so 4 GPUs in all. 4 per server equals the busiest server of the full run (10 questions over 3 servers: 4/3/3), so per-question times carry over to the projection.
- Swarm run 78404 started 2026-12-03 08:36 on node07 (4 GPUs), finished 18:43 (10 h 08 min in the job, 10.1 h answering); judge 78405 18:43–18:47.

**ArcticSwarm results** (our 100 questions, Qwen3-32B judge; earlier 9B rows from this file for reference):

| Condition | Accuracy | Answered | Wall | Notes |
|---|---|---|---|---|
| ArcticSwarm single agent, Qwen3.5-9B (as1) | **48.0%** | 100/100 | 2.65 h (1 server, 10 in flight) | T = 9,000 s never reached; 5 questions compacted, and each lost the verbatim question |
| ArcticSwarm swarm, Qwen3.5-9B (as1, T = 3,000 s) | **43.0%** | 100/100 (20 on its own, 80 forced at T) | 10.1 h (3 servers, 9 in flight) | own answers 16/20 correct, forced 27/80; 62 questions compacted, the orchestrator kept the verbatim question in all 100 |
| i-DeepSearch masking, 9B (ids1) | 50.0% | 100/100 | | |
| r11 (r10 + get_document), 9B | 47.0% | 79/100 | | |
| Paper, Qwen3.5-27B, single agent / swarm (830 questions, GPT-4.1 judge) | 48.4% / 82.6% | | | not directly comparable |

- Single-agent smoke (2 questions): both answered; 21 model calls and 1,235,243 / 9,200 prompt / output tokens, identical in their report and vLLM's counters; no compaction; `score.py` reads the records with no issues. Qwen3.5-9B thinks briefly here (~765 reasoning tokens per question).
- **Swarm pilot at the paper's budget stopped (07:31, 1 h 45 min in).** Only 1 of the first 4 questions had finished (bcp_1144: 3,909 s, 38 orchestrator turns, 5 teammates, 4.2M tokens end to end, peak prompt 182,701). The other 3 were still running, and T allows each 5.6 h, so 10 questions alone would outlast the 13-hour limit. The one server was saturated: KV cache 94%, prefix-cache hits 13% (single agent 55%), aggregate decode ~5 tok/s. Their 120 s client timeout fired 112 times (348 retries); each retry re-sent a long prompt to prefill. 7 compactions timed out ("Proactive compaction FAILED"), so contexts grew past 180K, and 96 source-scorer and 3 reflection calls failed. Kept as `results/aborted/bcp_u100_s42_as1_swarm_pilot10_paper-T20000-overloaded`.
- **Decision (user's rule: paper values on 10 questions, reduce if too slow; swarm ≤13 h).** `conf/swarm_budget.yaml` makes three changes:
  - T = 3,000 s, which keeps the staged wrap-up.
  - 3 questions per server (9 on 3 servers).
  - 1,800 s client timeout, so queued calls are not abandoned.
  Projection: (100 / 9) × (T + 150 s) + (T + 300 s) ≈ 10.6 h. Everything else stays at the paper's values: 16 subagents, 5 teammates, turn caps, 16,384 tokens per call, compaction at 180K, reviewers.
- Check: 3 questions with `swarm_budget.yaml` on 2 GPUs (one server, 3 in flight, the same per-server load as the full run), job 78394 on node08, 07:35. It verifies that the server keeps up (no client timeouts, compactions succeed) before the 13-hour run. It is not graded.
  - Healthy 43 min in:
    - 0 client timeouts, 0 failed compactions, 0 failed scorer or reflection calls.
    - Prefix-cache hits 63%, KV cache 35–55%, nothing waiting, decode 150–200 tok/s.
    - bcp_1144 finished in 2,027 s (pilot: 3,909 s), with 11.6M prompt tokens.
  - One quirk of their code: when a question finishes, calls in flight for the other questions fail once with `Bad file descriptor` / `Connection error` (38 client retries within 2 minutes), and their agent-level retry recovers. 2 `reasoning`-tool calls fell back to no thinking and failed. Left as is (their behaviour; no library patching); counted in the full run.
- **Single agent finished 08:25, all 100 answered** (`final_answer` 100; wall 9,543 s = 2.65 h; mean 845 s, max 3,602 s per question).
  - Their per-question totals: 1,048 calls, 65.7M prompt and 0.36M output tokens. vLLM counted 2,630 requests, 76.0M prompt and 1.58M generated tokens; the gap is the scorer and reflection calls their totals leave out.
  - 5 questions compacted, and all 5 lost the verbatim question.
- **The job then died before its end steps (no convert, no copy home).** My code push at 07:34 replaced `answer.sh` on NFS while bash was still reading it ("Stale file handle"), so judge 78390 found nothing.
  - Recovered by CPU job 78399 on node09 (`logs/recover_sa_78389.sh`; `recovery.txt` in the condition): end event = report.json time, `convert.py`, copy home.
  - No end-of-run vLLM snapshot exists, so `convert.py` now falls back to the last 15-s metrics sample and records that in `vllm_server_totals.source`. It may miss the final request.
  - Fix: the four Slurm wrappers now `source` their script, which bash reads whole before running, so a push can no longer break a running job. Pending jobs keep the batch script from submission, so 78395/78396 were resubmitted.
- Check 78394 result (3 questions, T = 3,000 s, one server; not graded):
  - End reasons: 1 `final_answer` (2,027 s) and 2 `forced_answer` (3,305 s: their wrap-up produced a report both times).
  - 6 subagents and 32–33 board messages per question.
  - 3 compactions, all in subagents; the orchestrator kept the verbatim question in all 3.
  - The quirk at a question's end (`Bad file descriptor`) occurred 4 times, and 3 `reasoning`-tool calls failed.
  - Mean 2,879 s per question projects 100 at 9 in flight to (100 / 9) × 2,879 + 3,305 ≈ 9.8 h.
- Single agent's judge: 78407 (node07, 2 GPUs, 5 min): **48.0%** (Qwen3-32B judge, 100 questions, 0 judge failures; `score.json`). See "ArcticSwarm results" below. Swarm run, all 100: 78404 (4 GPUs: retriever plus 3 servers; node07, node08 or node09), after the check and that judge, so ≤4 GPUs at a time. Its judge 78405 (2 GPUs) follows.
- **Swarm finished 18:43, all 100 answered; judge 78405: 43.0%** (0 judge failures; `score.json`). Below the single agent (48.0%): 36 both correct, 12 single agent only, 7 swarm only (McNemar exact p = 0.36, so not a significant difference either way on 100).
  - End reasons: 20 `final_answer` (16 correct; the single agent got 13 of the same 20), 80 `forced_answer` at T (27 correct; the single agent got 35 of the same 80). Mean 3,123 s, max 3,306 s per question.
  - The swarm almost always uses the full budget: on the 45 questions the single agent finished in under 10 min (it got 34 right), the swarm was forced at T on 31 and got 28 right. All 12 questions only the single agent got right ended in a forced report; the swarm had retrieved a gold document in 9 of them.
  - Gold document retrieved / correct when retrieved: swarm 72 / 43 (60%), single agent 67 / 48 (72%), ids1 74 / 49, r11 59 / 46. The swarm finds the answer document as often as i-DeepSearch but converts worse; at this T the loss is in finishing, not in finding.
  - Cost per question (mean): 132 model calls, 57 searches, 1.4 document reads, 7.5M input and 48K generated tokens (single agent: 10.5 calls, 14 searches, 0.66M / 3.6K). 5.2 teammates and 31 board messages per question. vLLM counted 24,491 requests, 1,027M prompt and 14.6M generated tokens in all.
  - Largest prompt p50 183K, max 223K. 62 questions compacted (153 compactions, 8 failed), mostly in subagents; the orchestrator's final prompt held the verbatim question in all 100.
  - Logs: 0 client timeouts; 68 `reasoning`-tool and 51 source-scorer calls failed; the end-of-question `Bad file descriptor` quirk 295 times, recovered by their retry.
  - Not a test of the paper's swarm: T is 3,000 s instead of 20,000 s (median 104 min per question in the paper), and the model is 9B instead of 27B.

## Layout

**Laptop (this repo, the only place code is edited)**

```
MAS_slms/
├── benchmarks.md
├── results/turing/              pulled from the cluster with sync.sh pull; never pushed back
└── search/
    ├── TURING_GUIDE.md
    ├── BROWSECOMP_PLUS_TIMING_PLAN.md
    ├── IMPLEMENTATION_PLAN.md
    └── bcp/
        ├── env.sh               paths, caches, pins (sourced by everything on Turing)
        ├── sync.sh              push code, pull results (rsync)
        ├── rsync.exclude
        ├── setup/               install_envs.sh, install_ideepsearch.sh, stage_assets.sh, verify_envs.sh
        ├── runner/              answer.sh, judge.sh, common.sh (shared start-up and timeline helpers),
        │                        run_answers.py (concurrent driver), judge.py (timed official judge), sample_metrics.py
        ├── ideepsearch/         answer.sh, make_questions.py, convert.py: i-DeepSearch run unmodified
        ├── tools/               make_manifest.py, score.py, report.py, mock preflight
        └── slurm/               setup, stage, verify, answer, ideepsearch_answer and judge .sbatch
```

**Turing home** (`~/mas_slms`, shared by all nodes, snapshotted, 50 GB quota)

```
~/mas_slms/
├── src/                         rsync mirror of the laptop repo
├── third_party/observation-masking/  i-DeepSearch at d60fff4, never edited (its venv is on node scratch)
├── third_party/BrowseComp-Plus/ upstream at 0469490, never edited
│   ├── .venv/                   uv, CPython 3.10, upstream uv.lock + flash-attn
│   └── .venv-serve/             uv, CPython 3.12, vLLM 0.32.0+cu129
├── tools/jdk-21/
├── data/                        plaintext question TSVs (stay on the cluster)
├── results/                     setup records, staging ledgers, finished run outputs
└── logs/                        Slurm logs (submit jobs from ~/mas_slms)
```

**Node scratch** (`/scratch/$USER/mas_slms` on each node; node-local; purged after about 15 days)

```
hf/hub/                  models and datasets at pinned revisions
hf/datasets/             Arrow caches
indexes/qwen3-embedding-8b/
data/                    decrypted dataset (plaintext)
cache/                   uv, vLLM, Triton, inductor, FlashInfer and CUDA caches
runs/<run_id>/           live trajectories and server logs, copied to home at job end
ideepsearch/             i-DeepSearch venv (~8 GB), tevatron checkout, Lucene jars, verbose agent logs
STAGED.tsv               staging ledger: asset, revision, bytes, seconds
```

| Storage | Contents | Size |
|---|---|---|
| Home, before setup | existing projects | 19.4 of 50 GB |
| Home, added | two venvs, JDK, CPython 3.10 | about 15 GB (estimate; measured after setup) |
| Scratch, per staged node | answer assets 50 GB, judge model 66 GB, caches | about 120 GB, with 6–13 TB free |

## Decisions

| Decision | Choice | Reason |
|---|---|---|
| Environments | Two **uv venvs** on **uv-managed CPython**, built inside a compute-node job | Matches the request to use uv. Envs don't depend on `module load`. The login node runs Rocky 9 while compute nodes run Ubuntu 22.04. |
| Locked env (`.venv`) | Upstream `uv.lock` unchanged (vLLM 0.9.0.1, torch 2.7.0, CUDA 12.6 runtime), Python 3.10, plus **flash-attn 2.8.3** prebuilt wheel | Required by the spec. tevatron's query encoder defaults to `flash_attention_2`, and the wheel avoids a source build. |
| Serving env (`.venv-serve`) | **vLLM 0.32.0+cu129**, torch 2.13.0+cu129, Python 3.12 | The node driver is **570.211 (CUDA 12.8)**. vLLM 0.33 and later publish CUDA 13 builds only, which this driver cannot run. 0.32.0 is the newest release with a CUDA 12 build. CUDA 12.9 runs on a 12.8 driver through minor-version compatibility. This is tested on an L40S at the start of preflight. |
| Java | Temurin **JDK 21** in `~/mas_slms/tools` | The retriever imports pyserini even when FAISS is selected. pyserini 1.2 needs Java 21, and the nodes have Java 11. |
| Model loading | Weights from node-local NVMe scratch. Models are passed as **pinned snapshot paths**, with `--served-model-name` set to the Hugging Face ID. Runs use `HF_HUB_OFFLINE=1`. | Every node runs exactly the staged revisions. Nothing is downloaded during a measured phase. |
| Revisions | Pinned in `env.sh` as of 2026-11-29 (models, corpus, queries and index) | The spec asks us to record them. Staging writes them to the ledger. |
| Upstream tooling | Call `.venv/bin/python` and `.venv-serve/bin/vllm` directly. **Never `uv run` or `uv sync`** in the upstream repo. | Both would re-sync the lock and remove flash-attn. |

## Nodes and GPUs: 8 GPUs on two L40S nodes

We use **all 8 GPUs**. That is also the whole account's cap, shared with about 30 labmates. Staging puts every asset on **both** node07 and node08, so either layout below works without re-downloading.

**Recommended: Layout B, one model per node, both at once**

| Node | Answering: GPU 0 | Answering: GPUs 1–3 | Then: GPUs 0–3 |
|---|---|---|---|
| node07 | Retriever: Qwen3-Embedding-8B encoder; FAISS flat search on CPU | **Qwen3.5-4B**, three vLLM servers, one per GPU (ports 8000–8002) | Judge 4B answers: **Qwen3-32B, tensor parallel 4** |
| node08 | Retriever (same configuration) | **Qwen3.5-9B**, three vLLM servers, one per GPU | Judge 9B answers: Qwen3-32B, tensor parallel 4 |

The answering servers are three independent processes rather than vLLM's `--data-parallel-size 3`. vLLM's data-parallel load balancer doesn't keep a conversation on one engine, so later turns would often land on an engine without the cached prefix. The driver instead pins each question to one server.

The two models share nothing, so each timing is clean, and total wall time is roughly halved. Each node judges its own model as soon as its answering finishes, so judging the faster model overlaps answering for the slower one.

This differs from the spec in two ways, and each is logged as startup time:
- Each node starts its own identical retriever, instead of one retriever kept warm across both runs.
- There are two judge engines, one per node, instead of one shared engine.

**Spec-literal alternative: Layout A.** One node runs the retriever, then the 4B run, then the 9B run, with the retriever kept warm throughout. The other node judges afterwards. The scripts are the same; only the submit lines change.

## Throughput: what is fixed, what we tune

**Fixed by the spec (not tuned):**
- sampling settings
- 10,000 generated tokens per call
- 20 calls and 58,000 input tokens per question (Qwen-Agent 0.0.27)
- 131,072-token engine context
- judge batch of 64
- no weight or KV-cache quantization
- no speculative decoding (decided 2026-11-29)

**Tuned for speed:**

| Lever | Setting | Effect | Status |
|---|---|---|---|
| Questions in flight | The upstream `qwen_client.py` runs **one question at a time**. Our driver runs N trajectories concurrently: a thread pool around the upstream client functions, isolated state per question, one resumable output file per question, and explicit `top_k=20`, `min_p=0` and penalties. | **The largest gain**: vLLM batches dozens of sequences instead of serving one. | to write |
| Replicas | 4B (8 GB) and 9B (17 GB) each fit on one 48 GB L40S, so we run three independent servers and pin each question to one of them | About 3x over a single GPU, with no tensor-parallel overhead and no prefix-cache misses | done |
| Two nodes | Layout B | About 2x on wall time | ready after staging |
| KV capacity | Qwen3.5 has 8 full-attention layers × 4 KV heads × 256 dims = **32 KiB/token**; the other 24 layers keep a fixed per-sequence state. At `--gpu-memory-utilization 0.92` that is about 1.0M tokens per GPU for 4B and 0.75M for 9B. | About 25–35 trajectories at 30K context per GPU, so 75–100 across DP 3. **All 100 questions can run at once**, which makes wall time about equal to the slowest trajectory. | confirm at preflight |
| Prefix caching | `--enable-prefix-caching`. Every turn resends the growing conversation. | Prefill of earlier turns is skipped. | check the hit rate (hybrid-model support) |
| Prefill batching | Chunked prefill on (default). Compare `--max-num-batched-tokens` 8192 and 16384. | Faster prefill on 20–58K contexts | preflight A/B |
| Startup | Weights on local NVMe. vLLM and torch.compile caches on scratch persist per node. | Second and later starts are faster. | done (`env.sh`) |
| Retriever | One encoder on GPU 0; FAISS flat search over 100K × 4096 on CPU | Tens of milliseconds per search; not expected to bottleneck | measure; microbatch only if it does (spec) |
| Judge | Qwen3-32B at TP 4 on each node, grading that node's model right after its answering, using upstream `evaluate_run.py` with batch 64 | Judging the faster model overlaps answering for the slower one; all 8 GPUs stay busy | to write |
| Setup | CPU-only jobs; parallel Xet downloads with 16 workers; both nodes staged at once | No GPU billing; the shared GPU cap stays free | running |

**Starting point for preflight:** 100 questions in flight per model, `--max-num-seqs 128`, utilization 0.92, prefix caching on. Back off if vLLM reports preemptions (`vllm:num_preemptions_total`) or the KV cache stays above about 95% used.

## Job types

| Work | How | Why |
|---|---|---|
| Push code, pull results | `search/bcp/sync.sh push` and `pull` on the laptop | One source of truth for code |
| Build envs, stage assets, CPU-side env checks | `sbatch`, 2 CPUs, **no GPU** | Setup never acquires GPUs. No GPU billing, and the shared 8-GPU cap stays free. More than 2 CPUs would get a billed GPU added. |
| Preflight and debugging, including the CUDA checks | interactive `salloc`, 4 GPUs, 6 h maximum | GPUs are held only for real work. Start services by hand and inspect outputs live. |
| Measured answering and judging | `sbatch`, 4 GPUs per node | Can run past 6 h, and timings don't depend on a terminal session |

## Phase 0: setup (running now)

```bash
# Laptop
search/bcp/sync.sh push

# Turing login node
cd ~/mas_slms
setup=$(sbatch --parsable -w node07 src/search/bcp/slurm/setup.sbatch)
sbatch -d afterok:$setup -w node07 src/search/bcp/slurm/stage.sbatch all
sbatch -d afterok:$setup -w node08 src/search/bcp/slurm/stage.sbatch all
sbatch -d afterok:$setup -w node07 src/search/bcp/slurm/verify.sbatch
```

Every Phase 0 job is CPU-only.

Phase 0 is done when all of these hold:
- `logs/bcp-verify-*.out` ends with `verify ok (CPU checks...)`.
- `~/.cache` did not grow.
- `results/staging/node07.tsv` and `node08.tsv` list every asset at its pinned revision.
- `results/setup/*.freeze.txt` exist.

## Phase 1: preflight (next)

1. **Manifest** (`bcp/tools/make_manifest.py`, to write). Check 830 distinct IDs, then sample with `random.Random(42).sample(sorted_ids, 100)`.
   - IDs, seed, dataset revision and Python version go to `bcp/manifests/` (IDs only; synced).
   - The 100-question TSV goes to `~/mas_slms/data/` (cluster only).
2. **Concurrent driver** (`bcp/runner/`, to write), as described in the throughput table. Per-call timing and token counts go to JSONL for the report.
3. **Interactive session on node07:**

   ```bash
   salloc -A priyesh.shukla -p u22 --qos=high -N1 -w node07 --gres=gpu:4 -c 32 --mem=240G -t 6:00:00
   srun --pty bash -l
   bash ~/mas_slms/src/search/bcp/setup/verify_envs.sh   # first: CUDA checks + Qwen3.5 vLLM smoke test
   source ~/mas_slms/src/search/bcp/env.sh; export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
   cd "$BCP_REPO"
   CUDA_VISIBLE_DEVICES=0 "$BCP_VENV/bin/python" searcher/mcp_server.py --searcher-type faiss \
     --index-path "$BCP_INDEX_DIR/qwen3-embedding-8b/corpus.shard*.pkl" \
     --model-name "$(bcp_snapshot Qwen/Qwen3-Embedding-8B)" --normalize \
     --k 5 --snippet-max-tokens 512 --transport sse --port 8080 &
   CUDA_VISIBLE_DEVICES=1,2,3 "$BCP_SERVE_VENV/bin/vllm" serve "$(bcp_snapshot Qwen/Qwen3.5-4B)" \
     --served-model-name Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --data-parallel-size 3 \
     --max-model-len 131072 --reasoning-parser qwen3 --language-model-only \
     --enable-prefix-caching --gpu-memory-utilization 0.92 &
   ```

4. **Check** on 2–3 questions with the upstream client, then with the driver:
   - a search round trip returns 5 snippets of 512 tokens
   - reasoning and tool calls parse (Qwen-Agent 0.0.27 reads `reasoning_content`, and newer vLLM may return `reasoning`; the GPU run of `verify_envs.sh` prints which one we get)
   - trajectory records contain the final answer and retrieved document IDs
   - a judge smoke test runs on a few answers
5. **Fix and record**: DP size, questions in flight, `--max-num-seqs`, `--max-num-batched-tokens`, timeouts. Repeat the checks for 9B.

## Phase 2: measured runs (batch)

`answer.sbatch MODEL` (to write) does the following:
1. Stage, which is a no-op on a staged node.
2. Start the retriever and vLLM.
3. Wait until both are healthy, logging startup time.
4. Run the driver over the 100 IDs.
5. Stop the services and copy the run to `~/mas_slms/results/<run_id>/`.

`judge.sbatch RUN_ID TAG` grades one model's run on the node that produced it.

```bash
cd ~/mas_slms
RID=bcp_u100_s42_20261130
a4=$(sbatch --parsable -w node07 src/search/bcp/slurm/answer.sbatch Qwen/Qwen3.5-4B $RID)   # add a LIMIT arg for a preflight
a9=$(sbatch --parsable -w node08 src/search/bcp/slurm/answer.sbatch Qwen/Qwen3.5-9B $RID)
sbatch -d afterany:$a4 -w node07 src/search/bcp/slurm/judge.sbatch $RID qwen3.5-4b
sbatch -d afterany:$a9 -w node08 src/search/bcp/slurm/judge.sbatch $RID qwen3.5-9b
# afterwards, on the login node:
python3 ~/mas_slms/src/search/bcp/tools/report.py ~/mas_slms/results/$RID
```

**What gets recorded, per model** (under `~/mas_slms/results/<run_id>/<tag>/`):

| File | Contents |
|---|---|
| `timeline.tsv` | job start, staging, manifest, retriever launch and ready, each vLLM server's launch and ready, driver start and end, shutdown |
| `calls.jsonl` | every LLM call: server, seed, start, first-token and end times, input, cached and output tokens, reasoning tokens, finish reason |
| `tools.jsonl` | every search: start and end times, query, returned document IDs, output size, errors |
| `questions.jsonl` | every attempt: latency, status, LLM calls, searches, token totals, time in LLM versus tools, whether it hit the call limit |
| `summary.json` | wall time, questions per minute, latency and token distributions, finish reasons, error counts, completion times |
| `run_config.json`, `services.txt` | driver settings, Qwen-Agent limits, sampling, package versions, exact service command lines |
| `metrics/` | GPU samples every 10 s; vLLM metrics every 15 s (queue, KV use, prefix-cache hits, preemptions, token counters); full `/metrics` dumps at start and end; node info |
| `trajectories/` | upstream-format records, which the official judge reads |
| `eval/`, `judge_timing.json`, `timeline_judge.tsv` | official judge outputs; engine startup versus grading time; per-batch tokens |

If a staged node is busy for a long time, drop `-w`. The job stages itself first, and the download is logged as setup time.

## Phase 3: collect and clean up

- On the laptop: `search/bcp/sync.sh pull <run_id>`, then compute the spec's report: timing, throughput, tokens, failures, pass@1, evidence recall.
- Delete `runs/<run_id>` on scratch once it has been copied home. When the experiment series ends, remove `/scratch/$USER/mas_slms` on both nodes, from a job on each node, as the cluster policy asks.

## Risks and open items

- **CUDA 12.9 build on driver 570.** The first step of preflight settles this.
  - Fallback 1: NVIDIA's forward-compatibility libraries, extracted to home and put on `LD_LIBRARY_PATH`. This works on L40S, which is a datacenter GPU, but not on the RTX 6000 nodes.
  - Fallback 2: ask hpc.admin@iiit.ac.in for a 575+ driver.
- **Reasoning field name**: Qwen-Agent 0.0.27 against vLLM 0.32 (see Phase 1, step 4).
- **Prefix caching for the hybrid Qwen3.5 architecture**: confirm the hit rate in preflight.
- **Shared GPU cap**: if labmates hold GPUs, our jobs wait with reason `AssocGrpGRES`. Check `squeue -A priyesh.shukla` before submitting.
- **Scratch purge** after about 15 days: rerun `stage.sbatch`, which is idempotent and resumes partial downloads.
- **Plaintext benchmark data**: the decrypted dataset, the question TSVs, and the trajectories and judge outputs (which contain question text) must never go to a public repo or website.
