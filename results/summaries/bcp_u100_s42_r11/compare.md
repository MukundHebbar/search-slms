| | 9B r7 20 calls | 9B r10 | 9B r11 (r10 + get_document) | 9B i-DeepSearch |
|---|---|---|---|---|
| Model-call cap | 20 | 100 | 100 | 500 |
| Context handling | Qwen-Agent trimming (58K) | forced answer at 75,000 tokens, no trimming | forced answer at 75,000 tokens, no trimming | observation masking: last 4 search turns kept |
| Questions in flight | 33 | 21 | 24 | 39 |
| **pass@1 (of 100)** | **34.0%** | **42.0%** | **47.0%** | **50.0%** |
| Final-answer rate (incl. forced) | 45.0% | 81.0% | 79.0% | 100.0% |
| Accuracy when answered | 75.6% | 51.9% | 59.5% | 50.0% |
| Answered on its own: n, accuracy | 45, 75.6% | 60, 65.0% | 40, 92.5% | 100, 50.0% |
| Forced to answer: n, answered, accuracy | – | 22, 21, 14.3% | 40, 39, 25.6% | – |
| Call-cap hit rate | 38.0% | 0.0% | 0.0% | 0.0% |
| &nbsp;&nbsp;end: final_answer | 45 | 60 | 40 | 100 |
| &nbsp;&nbsp;end: forced_answer | 0 | 21 | 39 | 0 |
| &nbsp;&nbsp;end: call_cap | 38 | 0 | 0 | 0 |
| &nbsp;&nbsp;end: output_truncated | 16 | 18 | 20 | 0 |
| &nbsp;&nbsp;end: agent_error | 1 | 0 | 0 | 0 |
| &nbsp;&nbsp;end: forced_no_answer | 0 | 1 | 1 | 0 |
| Model calls / question (mean, p50) | 15.7, 19 | 18.3, 19 | 18.2, 18 | 54.9, 44 |
| Search calls / question (mean) | 16.3 | 17.8 | 17.9 | 45.9 |
| Document reads (get_document / open) / question (mean) | 0.0 | 0.0 | 1.1 | 14.7 |
| Generated tokens / question (mean, vLLM server count) | 4,899 | 6,013 | 5,815 | 15,204 |
| Input tokens / question (mean) | 408,838 | 548,182 | 581,835 | 1,015,049 |
| Largest prompt (p50, max) | 54,333, 77,210 | 56,768, 74,877 | 64,829, 74,822 | 21,788, 65,335 |
| Questions with history truncation | 6 | 0 | 0 | 0 |
| Questions whose prompt lost the full question | 2 | 0 | 0 | 0 |
| Evidence recall (mean) | 48.0% | 51.5% | 48.3% | 66.9% |
| Judge: judged / failed / not judged | 45 / 0 / 55 | 81 / 0 / 19 | 79 / 0 / 21 | 100 / 0 / 0 |
| **Answering wall time (s)** | **1,177** | **1,557** | **1,579** | **3,290** |
| Consistency issues | 0 | 0 | 0 | 0 |
