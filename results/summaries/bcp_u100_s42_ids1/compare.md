| | 4B 20 calls (r7) | 4B forced@75K (r10) | 4B i-DeepSearch masking | 9B 20 calls (r7) | 9B forced@75K (r10) | 9B i-DeepSearch masking |
|---|---|---|---|---|---|---|
| Model-call cap | 20 | 100 | 500 | 20 | 100 | 500 |
| Context handling | Qwen-Agent trimming (58K) | forced answer at 75,000 tokens, no trimming | observation masking: last 4 search turns kept | Qwen-Agent trimming (58K) | forced answer at 75,000 tokens, no trimming | observation masking: last 4 search turns kept |
| Questions in flight | 48 | 33 | 56 | 33 | 21 | 39 |
| **pass@1 (of 100)** | **29.0%** | **34.0%** | **49.0%** | **34.0%** | **42.0%** | **50.0%** |
| Final-answer rate (incl. forced) | 34.0% | 50.0% | 100.0% | 45.0% | 81.0% | 100.0% |
| Accuracy when answered | 85.3% | 68.0% | 49.0% | 75.6% | 51.9% | 50.0% |
| Answered on its own: n, accuracy | – | 36, 88.9% | 100, 49.0% | – | 60, 65.0% | 100, 50.0% |
| Forced to answer: n, answered, accuracy | – | 45, 14, 14.3% | – | – | 22, 21, 14.3% | – |
| Call-cap hit rate | 49.0% | 0.0% | 0.0% | 38.0% | 0.0% | 0.0% |
| &nbsp;&nbsp;end: final_answer | 34 | 36 | 100 | 45 | 60 | 100 |
| &nbsp;&nbsp;end: call_cap | 49 | 0 | 0 | 38 | 0 | 0 |
| &nbsp;&nbsp;end: forced_no_answer | 0 | 31 | 0 | 0 | 1 | 0 |
| &nbsp;&nbsp;end: forced_answer | 0 | 14 | 0 | 0 | 21 | 0 |
| &nbsp;&nbsp;end: output_truncated | 17 | 19 | 0 | 16 | 18 | 0 |
| &nbsp;&nbsp;end: agent_error | 0 | 0 | 0 | 1 | 0 | 0 |
| Model calls / question (mean, p50) | 16.4, 20 | 20.3, 24 | 85.7, 77 | 15.7, 19 | 18.3, 19 | 54.9, 44 |
| Search calls / question (mean) | 15.9 | 19.3 | 58.1 | 16.3 | 17.8 | 46.0 |
| Generated tokens / question (mean, vLLM server count) | 4,909 | 6,826 | 21,502 | 4,899 | 6,013 | 15,204 |
| Input tokens / question (mean) | 420,645 | 678,815 | 1,969,994 | 408,838 | 548,182 | 1,015,049 |
| Largest prompt (p50, max) | 51,962, 62,232 | 68,378, 74,954 | 32,190, 92,618 | 54,333, 77,210 | 56,768, 74,877 | 21,788, 65,335 |
| Questions with history truncation | 0 | 0 | 0 | 6 | 0 | 0 |
| Questions whose prompt lost the full question | 0 | 0 | 0 | 2 | 0 | 0 |
| Evidence recall (mean) | 47.8% | 48.1% | 72.3% | 48.0% | 51.5% | 66.9% |
| Judge: judged / failed / not judged | 34 / 0 / 66 | 50 / 0 / 50 | 100 / 0 / 0 | 45 / 0 / 55 | 81 / 0 / 19 | 100 / 0 / 0 |
| **Answering wall time (s)** | **766** | **1,295** | **2,953** | **1,177** | **1,557** | **3,290** |
| Consistency issues | 0 | 0 | 0 | 0 | 0 | 0 |
