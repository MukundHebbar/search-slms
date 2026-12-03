| | 4B 20 calls (r7) | 4B 100 calls trimming (r7) | 4B 100 calls forced@75K (r10) | 9B 20 calls (r7) | 9B 100 calls trimming (r7) | 9B 100 calls forced@75K (r10) |
|---|---|---|---|---|---|---|
| Model-call cap | 20 | 100 | 100 | 20 | 100 | 100 |
| Context handling | Qwen-Agent trimming (58K) | Qwen-Agent trimming (58K) | forced answer at 75,000 tokens, no trimming | Qwen-Agent trimming (58K) | Qwen-Agent trimming (58K) | forced answer at 75,000 tokens, no trimming |
| Questions in flight | 48 | 48 | 33 | 33 | 33 | 21 |
| **pass@1 (of 100)** | **29.0%** | **32.0%** | **34.0%** | **34.0%** | **42.0%** | **42.0%** |
| Final-answer rate (incl. forced) | 34.0% | 43.0% | 50.0% | 45.0% | 73.0% | 81.0% |
| Accuracy when answered | 85.3% | 74.4% | 68.0% | 75.6% | 57.5% | 51.9% |
| Answered on its own: n, accuracy | – | – | 36, 88.9% | – | – | 60, 65.0% |
| Forced to answer: n, answered, accuracy | – | – | 45, 14, 14.3% | – | – | 22, 21, 14.3% |
| Call-cap hit rate | 49.0% | 7.0% | 0.0% | 38.0% | 1.0% | 0.0% |
| &nbsp;&nbsp;end: final_answer | 34 | 43 | 36 | 45 | 73 | 60 |
| &nbsp;&nbsp;end: call_cap | 49 | 7 | 0 | 38 | 1 | 0 |
| &nbsp;&nbsp;end: output_truncated | 17 | 37 | 19 | 16 | 20 | 18 |
| &nbsp;&nbsp;end: forced_no_answer | 0 | 0 | 31 | 0 | 0 | 1 |
| &nbsp;&nbsp;end: forced_answer | 0 | 0 | 14 | 0 | 0 | 21 |
| &nbsp;&nbsp;end: server_context_error | 0 | 13 | 0 | 0 | 6 | 0 |
| &nbsp;&nbsp;end: agent_error | 0 | 0 | 0 | 1 | 0 | 0 |
| Model calls / question (mean, p50) | 16.4, 20 | 31.7, 24 | 20.3, 24 | 15.7, 19 | 21.5, 20 | 18.3, 19 |
| Search calls / question (mean) | 15.9 | 30.7 | 19.3 | 16.3 | 20.8 | 17.8 |
| Generated tokens / question (mean) | 4,909 | 10,674 | 6,826 | 4,899 | 8,034 | 6,013 |
| Input tokens / question (mean) | 420,645 | 1,677,885 | 678,815 | 408,838 | 837,873 | 548,182 |
| Largest prompt (p50, max) | 51,962, 62,232 | 65,125, 131,014 | 68,378, 74,954 | 54,333, 77,210 | 61,478, 130,405 | 56,768, 74,877 |
| Questions with history truncation | 0 | 57 | 0 | 6 | 48 | 0 |
| Questions whose prompt lost the full question | 0 | 25 | 0 | 2 | 14 | 0 |
| Evidence recall (mean) | 47.8% | 50.4% | 48.1% | 48.0% | 49.5% | 51.5% |
| Judge: judged / failed / not judged | 34 / 0 / 66 | 43 / 0 / 57 | 50 / 0 / 50 | 45 / 0 / 55 | 73 / 0 / 27 | 81 / 0 / 19 |
| **Answering wall time (s)** | **766** | **6,352** | **1,295** | **1,177** | **6,048** | **1,557** |
| Consistency issues | 0 | 0 | 0 | 0 | 0 | 0 |
