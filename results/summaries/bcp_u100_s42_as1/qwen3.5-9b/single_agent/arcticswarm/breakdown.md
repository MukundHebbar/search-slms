# Evaluation Breakdown

## Summary

| Dataset | AO Acc | Avg Lat | P50 Lat | P90 Lat | Errors | Avg Tokens | Avg Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 0.000 | 844.9s | 688.5s | 1895.2s | 0 | 661,026 | 10.5 |

## Latency Breakdown

| Dataset | llm_planning | ..llm_other_tool_turns | ..llm_text_turns | web_search | web_fetch | load_skill | calculator | overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 325.8s (38.6%) | 172.7s (20.4%) | 96.3s (11.4%) | 519.0s (61.4%) | 0.0s (0.0%) | 0.0s (0.0%) | 0.0s (0.0%) | 0.1s (0.0%) |

## Token Breakdown

| Dataset | Orch Input | Orch Output | Cache Read | Cache Create | Reasoning | Orch Total | Out: Tool | Out: Text-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 657,474 | 3,552 | 0 | 0 | 2,322 | 661,026 | 2,515 (76.4%) | 778 (23.6%) |

## Avg Tool Call Distribution

| Dataset | calculator | load_skill | web_fetch | web_search | Total |
|---|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 0.0 | 0.0 | 0.2 | 14.2 | 14.4 |
