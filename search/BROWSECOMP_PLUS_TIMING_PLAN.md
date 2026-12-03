# BrowseComp-Plus timing baseline

## Goal

Measure end-to-end wall time for the same 100 BrowseComp-Plus questions on `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B`. Run one complete trajectory per question per model. This gives 200 attempts and up to 200 judge prompts. Measure the full workload directly. Report pass@1 accuracy alongside timing.

Use the original paper’s search-only protocol and the current official local evaluator. The released Qwen runner was documented for Qwen3-32B. This run adapts it to Qwen3.5 and adds request concurrency. The paper used GPT-4.1 for answer grading. This run uses the repo’s Qwen3-32B judge.

## Question sourcing

1. Use the official [Tevatron BrowseComp-Plus question dataset](https://huggingface.co/datasets/Tevatron/browsecomp-plus). It has one question split, `test`, with 830 questions. Record the dataset revision used. From the pinned benchmark repo, use its download and decryption helper:

   ```bash
   python scripts_build_index/decrypt_dataset.py --output data/browsecomp_plus_decrypted.jsonl --generate-tsv topics-qrels/queries.tsv
   ```

2. Read the decrypted JSONL, check that it contains 830 distinct `query_id` values, and sort those IDs as strings. Draw 100 uniformly without replacement using Python’s `random.Random(42).sample(sorted_ids, 100)`. Save the resulting ordered IDs, seed, dataset revision, and Python version. Use that saved manifest for reruns.
3. Join those IDs back to the official question text. Write a headerless two-column TSV in sample order, with `query_id` and `query`. Verify all 100 unique IDs resolve to official questions and reference answers. Give both Qwen models the same TSV and keep answers and relevance labels on the evaluator side.
4. Label the reported results **BrowseComp-Plus test, uniform 100-question subset, seed 42**.

## Retrieval

- Keep each question independent. Use the official no-document-reader query template, including its answer, citation, and confidence instructions.
- Expose only the local `search` tool. A question can make repeated searches. Use the official fixed corpus, prebuilt normalized **Qwen3-Embedding-8B / FAISS** index, **top 5** results per call, and the **first 512 tokens per document**. Keep the full 100,195-document corpus indexed for both runs. The corpus is published separately under a split named `train`.

## Locked sampling and budgets

| Setting | Answering | Grading |
|---|---|---|
| Model | `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` | `Qwen/Qwen3-32B` |
| Thinking | Enabled | Disabled |
| Temperature | `0.7` | `0.7` |
| `top_p` | `0.8` | `0.8` |
| `top_k` | `20`, explicit | `20` |
| `min_p` | `0.0` | `0.0` |
| Presence and frequency penalties | `0.0` each | `0.0` each |
| Repetition penalty | `1.0` | `1.0` |
| Output cap | **10,000 generated tokens per model call**, including reasoning | **4,096 generated tokens per judgment** |
| Client limits | **20 model calls per question** and **58,000 input tokens per call** from Qwen-Agent 0.0.27 | One rubric judgment per completed answer |
| Engine context | **131,072 tokens** if supported by the deployment | Use the official evaluator’s engine defaults |
| Scheduling | Bounded concurrent question trajectories through vLLM | **64 prompts per submitted batch** and hardware-dependent tensor parallelism |

The stock answering client explicitly sends temperature and `top_p`. The documented Qwen3-32B server inherits `top_k=20` from its checkpoint. Set it explicitly for both Qwen3.5 models and record the effective settings. Keep the per-call generation cap, client input limit, and engine context limit distinct. If the planned hardware cannot support the context configuration, report that before changing it.

## Turing environment setup

Run from the benchmark repo root. Check `uv --version`, available storage, and model and dataset cache locations. Record Python, PyTorch, CUDA build, and vLLM versions. Both environments are **uv venvs on uv-managed CPython**: **3.10** for the original repo lock and **3.12** for serving. Build them on a compute node. Check the actual NVIDIA driver on the target compute node before choosing the Qwen3.5 serving wheel. Exact commands, pins, and the verified driver are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and `bcp/`.

Use two virtual environments. The pinned repo lock includes **vLLM 0.9.0.1**, **PyTorch 2.7.0**, and a **CUDA 12.6 runtime package**. Keep the lock for the retriever, client, and judge. Serve Qwen3.5 in a separate environment. Pick a published vLLM wheel that supports both Qwen3.5 checkpoints, Python 3.12, the allocated GPU, and its driver. A CUDA toolkit module changes the toolkit available to the process. The node driver still determines runtime compatibility.

```bash
git clone https://github.com/texttron/BrowseComp-Plus.git
cd BrowseComp-Plus
git checkout 046949032b0328319cc9a02663a759ec601d9402
uv python install 3.10 3.12
uv sync --locked --managed-python --python 3.10

uv venv --managed-python --python 3.12 .venv-serve

# Pinned after checking the node driver (570.211, CUDA 12.8) and published variants:
# BCP_VLLM_VERSION=0.32.0, BCP_CUDA_VARIANT=cu129 (0.33+ publish cu130 only).
uv pip install --python .venv-serve/bin/python \
  --extra-index-url "https://wheels.vllm.ai/${BCP_VLLM_VERSION}/${BCP_CUDA_VARIANT}" \
  --torch-backend "$BCP_CUDA_VARIANT" "vllm==$BCP_VLLM_VERSION"
```

Use `.venv/bin/python` for decryption, retrieval, the agent client, and grading. Use `.venv-serve/bin/vllm` for answering. For the benchmark README’s FlashAttention dependency, verify a compatible prebuilt wheel for the locked environment first. If a source build is necessary, check the compiler and toolkit against the locked PyTorch build before loading a CUDA module. The CUDA 12.6 runtime in the lock is supplied by the Python packages. The planned retriever uses FAISS. The repo also includes the Java-dependent Pyserini/BM25 path. Keep both package lists with the run metadata.

Download only the 8B dense index files from the official index repository. Record the revision. Use the available Hugging Face CLI, `hf` or the older `huggingface-cli`.

```bash
hf download Tevatron/browsecomp-plus-indexes --repo-type dataset \
  --revision "$BCP_INDEX_REVISION" --include "qwen3-embedding-8b/*" --local-dir indexes
```

### Start and verify the local services

Run these commands in separate terminals on the compute node. Set `BCP_ANSWER_MODEL` to the answering checkpoint. Use distinct ports if both answering servers are active on the same host.

```bash
# Retrieval terminal. The URL-only Qwen-Agent client uses SSE.
.venv/bin/python searcher/mcp_server.py --searcher-type faiss \
  --index-path 'indexes/qwen3-embedding-8b/corpus.shard*.pkl' \
  --model-name Qwen/Qwen3-Embedding-8B --normalize \
  --k 5 --snippet-max-tokens 512 --transport sse --port 8080

# Answering terminal. Use the parser supported by the pinned Qwen3.5 build.
.venv-serve/bin/vllm serve "$BCP_ANSWER_MODEL" --host 127.0.0.1 --port 8000 \
  --reasoning-parser qwen3 --max-model-len 131072 \
  --language-model-only --enable-prefix-caching
```

The vLLM command assumes the chosen build supports these flags and the planned context fits. Apply the effective sampling settings in the answering client. Connect it to `http://127.0.0.1:8000/v1` and `http://127.0.0.1:8080/mcp`. Preserve the pinned Qwen-Agent tool formatting and validate a full search round trip. If a newer client uses streamable HTTP, configure that transport on both the server and the client.

Preflight the two answering checkpoints and the official judge on the target GPUs before measuring. Verify reasoning and tool-call parsing, the five search snippets, trajectory fields, the judge’s thinking-disabled template, and per-model scoring. Treat model downloads, kernel warmup, and judge-engine startup as setup or startup time. Preserve the benchmark settings if an environment fix is needed.

## Implementation and throughput

1. Start the local dense retriever once and keep it warm across both runs. Use the official ranker and response formatting. Consider query-embedding microbatching only if measured retrieval latency is a bottleneck, and verify ranked document IDs against the stock path before using it.
2. Serve each answering checkpoint through a pinned Qwen3.5-compatible vLLM version. Validate the reasoning and tool-call integration with the Qwen-Agent wrapper. Use text-only serving and automatic prefix caching where supported. Keep chunked prefill enabled where supported. Record actual cache hits and preemptions. Use the released checkpoint without weight or cache quantization.
3. Run multiple questions in flight with isolated conversation state. Preserve the ordered model–search–model loop within each trajectory. Let vLLM continuously batch ready turns across trajectories. Fix and record concurrency and engine scheduling limits for each measured phase. Use unique, resumable output keys based on model and query ID, including for simultaneous completions.
4. Run official grading after generation. Reuse one warm judge engine across both models, preserve the official rubric and parsing, and aggregate results separately per answering model. Keep the judge batch size at 64.
5. Before the measured phase, verify that the agent can emit a search call, consume the result, finish, and produce a record with its final answer and retrieved document IDs. Log the preflight separately. Run the entire 100-question measurement per model at the frozen settings.

## Timing and output

- Record setup and startup separately from warm execution. Report 4B answering, 9B answering, and judging wall time independently. The answering phase includes retrieval and the last slow trajectories. If phases overlap, record actual end-to-end wall time and the overlap.
- Save the manifest, raw trajectories, judge outputs, and run settings. Record model and index revisions, benchmark and software revisions, seeds where supported, GPU models and placement, tensor parallelism, concurrency, and engine scheduling settings.
- Report per-model questions per minute, median and p95 question latency, model calls and search calls per question, input and generated tokens, grader throughput, and failure counts. Report pass@1 accuracy, evidence recall, and completion rate.
- Reconcile each model’s records against the 100 planned IDs. Count exhausted, timed-out, or incomplete agent trajectories as unsuccessful. Record infrastructure errors separately and retry recoverable failures. Retry failed judge batches from saved answers. Track unresolved judging failures explicitly and keep the denominator visible.

## Pending before launch

- Generate and validate the 100-query manifest using the procedure above.
- Verify the node driver and pin the corresponding Qwen3.5 vLLM wheel. Confirm that both virtual environments can import PyTorch and initialize CUDA on the compute node.
- The maximum in-flight question count and vLLM scheduling limits for each answering model, judge tensor-parallel size, and operational timeout policy. Record these before the timing run. Keep retries and startup visible in the timing report.

## References

- [BrowseComp-Plus paper, sections 4.2–4.3 and Table 1](https://aclanthology.org/2026.acl-long.1023.pdf)
- [Pinned official repo, commit 0469490](https://github.com/texttron/BrowseComp-Plus/tree/046949032b0328319cc9a02663a759ec601d9402)
- [Official Qwen serving and dense retrieval instructions](https://github.com/texttron/BrowseComp-Plus/blob/046949032b0328319cc9a02663a759ec601d9402/docs/qwen.md)
- [Official local judge](https://github.com/texttron/BrowseComp-Plus/blob/046949032b0328319cc9a02663a759ec601d9402/scripts_evaluation/evaluate_run.py)
- [Official BrowseComp-Plus document corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus)
- [vLLM optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/)
- [vLLM CUDA wheel installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
- [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
