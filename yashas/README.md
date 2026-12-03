# Yashas: BrowseComp-Plus experiments (status 2026-12-03)

Goal (see the project brief): a training-free system, later RL, that lets small models (Qwen3.5-4B/9B class) do
long-horizon knowledge work far beyond their size. So far this folder holds a diagnosis of where small agents fail
on BrowseComp-Plus, first tests of a teacher/student idea, and two published baselines reproduced on our questions.

Everything uses **Mukund's 100 questions** (`results/summaries/manifests/bcp_test_u100_seed42.json`), or a
fixed random 50 of them (seed 0). The judge is Qwen3-32B with the official BrowseComp-Plus grader prompt.
Following the repo rule, nothing here quotes benchmark questions, answers, queries or trajectories. `results/` holds
per-question IDs, booleans and numbers only. Raw outputs stay on Turing under `~/browsecomp/` and
`/scratch/{node07,node08}/yashas.kotre/browsecomp/`.

## Headline numbers

| Model | Harness | Questions | Accuracy | Tool calls / q | Wall time / q* |
|---|---|---|---|---|---|
| Qwen3.5-9B | Mukund r11 (official BCP style, Qwen3-Embedding-8B, top-5 x 512 tokens + get_document) | 100 | 47% | ~19 | 5 min |
| Qwen3.5-9B | ours, official style (qwen-agent tool format, same settings as r11) | 50 | 52% (Mukund on the same 50: 44%) | ~16 | 6.4 min |
| Qwen3.5-9B | ours + learned opening briefing (teacher-as-experimenter, below) | 50 | 48% | ~15 | 7.8 min |
| Qwen3.5-9B | Harness-Search, our re-implementation, 40 policy turns | 50 | 40% | 24 searches + 5 reads | 17 min |
| **DR-Tulu2-4B** (RL-trained) | **DR Tulu 2 harness** (BM25 top-10 + grep-style "web terminal", 150 calls, 256K context) | 100 | **57%** (~60% after documented label errors) | 89 | 56 min |
| Qwen3.5-9B | DR Tulu 2 harness | 100 | 27% | 53 | 16 min |

\*Wall time per question with many questions in flight, on L40S GPUs. Not directly comparable across rows.
DR Tulu 2 reports 53.1% on all 830 questions with a GPT-4.1 judge, so our 57% on 100 questions (Qwen3-32B judge) reproduces it.
The judge rows above used the earlier judge (sampling at temperature 0.7); see "Judge" below.

## What we learned

1. **Audit of Mukund's r11 9B run** (`code/analysis/`, `results/audit_r11_*.json`):
   - When the gold doc appears in a search result, the 9B gets 78% right. When it never appears, it gets 1 of 41.
   - The 41 "never found" failures are mostly near misses: in 21 of 25 never-saw-evidence cases, one of the agent's
     own queries had evidence in its top 100. A clue copied verbatim from the question, or the whole question,
     beats the agent's own queries in 10 of 25.
   - Evidence docs form loose clusters in embedding space: with 50 nearest neighbours, all evidence docs of a
     question are connected in 48 of 100 questions. In 13 of 24 never-found failures, a doc the agent *saw*
     had an evidence doc among its 10 nearest neighbours.
   - Recognition is weak in the loop but fine when asked directly. Shown gold docs are discussed in the next
     thought only 47% of the time and opened 41% of the time, yet an explicit relevance judgment of the same
     previews reaches F1 about 90.
   - 59 of 100 runs never answered on their own: 39 forced at 75K tokens, and 20 whose thinking ran past
     10K tokens in one turn (0 correct). A third of searches repeat an earlier query.
   - Stated confidence is calibrated in r11 (85% or higher → 93% correct). Only 26 questions are solved in all
     three of Mukund's runs, while 64 are solved in at least one.
2. **Harness format matters a lot for Qwen3.5.** Serving Qwen3.5-9B with vLLM's native tool format
   (`qwen3_xml` parser, tools passed natively) made 64% of runs degenerate into looped thinking, giving 26% on our
   50 questions. Switching to qwen-agent's text tool format with reasoning passed back gave 52%. This is the
   `official_harness/tts.py` agent loop. Note that vLLM 0.28's tool parser strips text tool calls even when
   no tools are sent.
3. **Teacher/student probes (training-free), so far negative:**
   - *Relevance drill* (195 items). The 9B judges previews well (F1 about 90), and lessons from a privileged
     same-model teacher add nothing (`drills_summary.json`).
   - *Query drill* (67 stuck points). Mostly dominated by runaway thinking (78% of attempts used up 6K tokens).
     The privileged teacher's own answer-free queries reach evidence in only 14 of 62.
   - *Teacher as experimenter.* On 100 training questions (disjoint from the test 100), five query strategies
     were scored against the qrels (`teacher_experimenter_memory.json`). The learned opening procedure is just
     "search the whole question" (evidence in the top 10 for 59% of training questions). As a briefing on the
     test 50, it gave 48% vs 52% (7 fixed, 9 broken), i.e. no effect.
4. **Harness-Search (arXiv 2610.05382) is fixed scaffolding with no learning.** Our re-implementation with the
   9B in all roles scores 40% vs 52%: 31 of 50 runs exhaust the 40-turn budget, and the forced curate/redirect
   cycles cost about 20% of turns. Their paper and repo report only recall on BrowseComp-Plus, never answer
   accuracy. An unmodified run of their repo (their chunked corpus, Qdrant + BM25 + reranker) is set up in
   `harness_search/official_repo_run/` but paused (GPU quota).
5. **DR Tulu 2 (allenai/DR-Tulu2-4B) is the strongest small baseline** (`drtulu/`, `results/drtulu_*`):
   - It finishes 97 of 100 runs with an answer, and it is fully local (`browse` resolves URLs against the
     corpus; no live web).
   - Its 43 failures: never saw evidence 10; saw evidence but never the gold doc 12; gold shown but never
     opened 8; opened the gold doc but answered wrong 10, about half of which are label or judge noise;
     no answer 3.
   - When stuck, it tends to commit to a famous entity from memory even though its own text says constraints
     don't match. Wrong runs search far more than right ones (75 vs 42 searches).
   - Training, not the harness, explains its lead: the 9B in the same harness drops to 27%, uses tool names
     that don't exist, and browses less than half as often.
   - It is slow on L40S: about 5.7M prompt tokens processed per question, and its vLLM flags enable prefix
     caching without `--mamba-cache-mode align` (needed for Qwen3.5's hybrid layers). A controlled 10-question
     benchmark of that fix is running.

## Judge

`code/judge/judge.py` is the fixed judge used from now on. It keeps the official prompt but:
- uses greedy decoding instead of temperature 0.7;
- counts a normalized exact match of the extracted answer as correct;
- reports a second "with documented label fixes" score from `label_fixes.json`. That file stays on the
  cluster because it contains answers; each entry is backed by corpus evidence.

Earlier numbers in this README were **not** regraded.

## Code map (`code/`)

| Folder | What |
|---|---|
| `official_harness/` | `tts.py`: our official-style BrowseComp-Plus agent loop (qwen-agent tool format; Qwen3-Embedding-8B retriever in-process) plus the teacher-as-experimenter `learn` phase; Slurm scripts; the old judge |
| `analysis/` | trace extraction and failure audit of Mukund's r11 (`extract.py`, `analyze.py`, `failures.py`), the embedding-space audit (`embed_audit.py`), the privileged self-teaching drills (`drills.py`) |
| `harness_search/` | our Harness-Search re-implementation (`hs.py`); `official_repo_run/` sets up and runs the authors' repo (plus a 3-line patch that makes it emit BCP answers) |
| `drtulu/` | DR Tulu 2 without containers on Turing (setup, run, 9B-in-harness run, caching benchmark), answer extraction with their own rule, failure categorisation, token/timing stats |
| `skimsearchagent/` | early SkimSearchAgent (ielab) runs: search-cap patch, configs (superseded by the above) |
| `browsecomp_plus_repo/` | early setup of the official BrowseComp-Plus repo plus a Qwen3-Reranker searcher (superseded) |
| `judge/` | the fixed judge |
| `common/` | env files, the result sanitizer that produced `results/` |

## In progress / next

- DR Tulu caching benchmark (10 questions: original vLLM flags vs `--mamba-cache-mode align`).
- DR-Tulu2-4B in the official-style harness on the 100 questions: is it strong with ~19 tool calls instead of ~90?
- Next step: design a teacher/student continual-learning recipe on top of DR Tulu (the strongest small agent)
  or the 9B. It must beat about 57–60% from a trained 4B, ideally at much lower compute.
