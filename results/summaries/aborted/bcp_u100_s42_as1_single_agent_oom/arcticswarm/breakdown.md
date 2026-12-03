# Evaluation Breakdown

## Summary

| Dataset | AO Acc | Avg Lat | P50 Lat | P90 Lat | Errors | Avg Tokens | Avg Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 0.000 | 226.7s | 81.8s | 662.5s | 74 | 398,437 | 2.4 |

## Latency Breakdown

| Dataset | llm_planning | ..llm_other_tool_turns | ..llm_text_turns | web_search | web_fetch | overhead |
|---|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 150.4s (66.4%) | 113.0s (49.8%) | 37.4s (16.5%) | 351.9s (155.3%) | 0.0s (0.0%) | 0.1s (0.0%) |

## Token Breakdown

| Dataset | Orch Input | Orch Output | Cache Read | Cache Create | Reasoning | Orch Total | Out: Tool | Out: Text-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 395,839 | 2,598 | 0 | 0 | 1,615 | 398,437 | 741 (79.2%) | 195 (20.8%) |

## Avg Tool Call Distribution

| Dataset | web_fetch | web_search | Total |
|---|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 0.2 | 11.8 | 11.9 |
