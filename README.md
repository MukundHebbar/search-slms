# search-slms

Agentic deep search with small language models (Qwen3.5-4B / 9B) on BrowseComp-Plus, run on IIIT's Turing
cluster. The model and harness are evaluated together: our own runner with different context policies, and two
published systems run unmodified (i-DeepSearch observation masking, Snowflake ArcticSwarm).

## Layout

| Path | What |
|---|---|
| `benchmarks.md` | benchmark shortlist and selection criteria |
| `search/IMPLEMENTATION_PLAN.md` | **start here**: status, every setting and why, run log, results tables |
| `search/BROWSECOMP_PLUS_TIMING_PLAN.md` | experiment design (sampling, budgets, what to report) |
| `search/TURING_GUIDE.md` | cluster facts, account limits, verified Slurm settings |
| `search/bcp/` | code: `env.sh` (all pins and paths), `runner/` (our agent loop, retrieval server, judge), `ideepsearch/` and `arcticswarm/` (adapters for the published systems), `setup/`, `slurm/`, `tools/` (`score.py` and checks), `sync.sh` |
| `results/summaries/` | per-run summaries copied from the cluster (see below) |
| `yashas/` | Yashas's experiments: failure audit of r11, teacher/student probes, our official-style harness, Harness-Search and DR Tulu 2 reproductions (start at `yashas/README.md`) |

## Results in this repo

All runs use the same 100 BrowseComp-Plus questions (`results/summaries/manifests/bcp_test_u100_seed42.json`),
Qwen3-Embedding-8B retrieval and the official Qwen3-32B judge. Accuracy (pass@1, of 100), as of 2026-12-03:

| Run | Setup | 4B | 9B |
|---|---|---|---|
| r6 | pilot of the 20-call setting | 25% | 34% |
| r7 c20 / c100 | 20 / 100 model calls, Qwen-Agent context trimming | 29% / 32% | 34% / 42% |
| r10 | 100 calls, forced answer at 75K tokens | 34% | 42% |
| r11 | r10 + `get_document` | – | 47% |
| ids1 | i-DeepSearch observation masking (500 calls) | 49% | 50% |
| as1 | ArcticSwarm single agent | – | 48% |
| as1 | ArcticSwarm swarm (time per question cut to 3,000 s) | – | running |

`IMPLEMENTATION_PLAN.md` has the full comparison tables and the caveats.

`results/summaries/` holds only summary files: `score.json`, `summary.json`, run and agent configs, `services.txt`,
timelines, judge totals with per-query correct/recall by query ID, comparison notes, the manifest and environment
freezes. It does **not** hold trajectories, judge transcripts, logs or anything else that quotes BrowseComp-Plus
questions or answers. The benchmark ships those encrypted to keep them out of training data. Full outputs stay on
the cluster (`~/mas_slms/results`). Refresh this copy with `search/bcp/sync.sh summaries`; which files are copied
is set by `search/bcp/summaries.filter`.
