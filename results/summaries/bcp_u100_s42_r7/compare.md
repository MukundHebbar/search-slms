| | 4B r6 (pilot) | 4B 20 calls | 4B 100 calls | 9B r6 (pilot) | 9B 20 calls | 9B 100 calls |
|---|---|---|---|---|---|---|
| Model-call cap | 20 | 20 | 100 | 20 | 20 | 100 |
| Questions in flight | 48 | 48 | 48 | 33 | 33 | 33 |
| **pass@1 (of 100)** | **25.0%** | **29.0%** | **32.0%** | **34.0%** | **34.0%** | **42.0%** |
| Final-answer rate | 29.0% | 34.0% | 43.0% | 40.0% | 45.0% | 73.0% |
| Accuracy when answered | 86.2% | 85.3% | 74.4% | 85.0% | 75.6% | 57.5% |
| Call-cap hit rate | 56.0% | 49.0% | 7.0% | 49.0% | 38.0% | 1.0% |
| &nbsp;&nbsp;end: final_answer | 29 | 34 | 43 | 40 | 45 | 73 |
| &nbsp;&nbsp;end: call_cap | 56 | 49 | 7 | 49 | 38 | 1 |
| &nbsp;&nbsp;end: output_truncated | 15 | 17 | 37 | 11 | 16 | 20 |
| &nbsp;&nbsp;end: server_context_error | 0 | 0 | 13 | 0 | 0 | 6 |
| &nbsp;&nbsp;end: agent_error | 0 | 0 | 0 | 0 | 1 | 0 |
| Model calls / question (mean, p50) | 16.8, 20 | 16.4, 20 | 31.7, 24 | 16.3, 20 | 15.7, 19 | 21.5, 20 |
| Search calls / question (mean) | 16.4 | 15.9 | 30.7 | 15.8 | 16.3 | 20.8 |
| Generated tokens / question (mean) | 4,874 | 4,909 | 10,674 | 4,237 | 4,899 | 8,034 |
| Input tokens / question (mean) | 439,201 | 420,645 | 1,677,885 | 419,534 | 408,838 | 837,873 |
| Largest prompt (p50, max) | 54,771, 63,795 | 51,962, 62,232 | 65,125, 131,014 | 54,280, 65,212 | 54,333, 77,210 | 61,478, 130,405 |
| Questions with history truncation | not recorded | 0 | 57 | not recorded | 6 | 48 |
| Questions whose prompt lost the full question | not recorded | 0 | 25 | not recorded | 2 | 14 |
| Evidence recall (mean) | 50.4% | 47.8% | 50.4% | 50.7% | 48.0% | 49.5% |
| Judge: judged / failed / not judged | 29 / 0 / 71 | 34 / 0 / 66 | 43 / 0 / 57 | 40 / 0 / 60 | 45 / 0 / 55 | 73 / 0 / 27 |
| **Answering wall time (s)** | **694** | **766** | **6,352** | **897** | **1,177** | **6,048** |
| Consistency issues | 0 | 0 | 0 | 0 | 0 | 0 |
