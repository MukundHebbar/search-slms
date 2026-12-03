# Evaluation Breakdown

## Summary

| Dataset | AO Acc | Avg Lat | P50 Lat | P90 Lat | Errors | Avg Tokens | Avg Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 0.000 | 166.6s | 264.8s | 264.8s | 0 | 622,222 | 10.5 |

## Latency Breakdown

| Dataset | llm_planning | ..llm_other_tool_turns | ..llm_text_turns | web_search | overhead |
|---|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 135.1s (81.1%) | 107.1s (64.3%) | 28.0s (16.8%) | 31.4s (18.9%) | 0.1s (0.1%) |

## Token Breakdown

| Dataset | Orch Input | Orch Output | Cache Read | Cache Create | Reasoning | Orch Total | Out: Tool | Out: Text-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BROWSECOMP_PLUS_V1 | 617,622 | 4,600 | 0 | 0 | 3,250 | 622,222 | 3,614 (78.6%) | 986 (21.4%) |

## Avg Tool Call Distribution

| Dataset | web_search | Total |
|---|---:|---:|
| BROWSECOMP_PLUS_V1 | 19.5 | 19.5 |
