# Benchmarks for Agentic Knowledge Work

## Purpose

Maintain a shortlist of benchmarks for knowledge-work tasks in agentic systems. Evaluate the **entire system**, rather than fixing the harness and evaluating only the underlying model.

## Selection Criteria

Prefer benchmarks and tasks that:

- Require retrieval or search; tool calling.
- Require memory/context management.
- Allow multi-agent setups and some degree of splitting work across agents
- harness and system layer shouldnt be fixed by the benchmark.
- Leave room for improvement in small language model (SLM) performance.
- Use realistic, less curated data rather than only clean sources such as Wikipedia.
- Do not restrict everything to one domain
- Considering setup complexity and externel api(cannot spend too much on credits required by the benchmark components like simulators and personas, judges etc)

## Keywords and Research Themes

- **System design:** harnesses, multi-agent systems, and decision models.
- **Memory:** continuously forming and updating memory; storing and reusing procedures.
- **Retrieval:** search, knowledge bases, and knowledge-work tasks.
- **Verification and stopping:** deciding whether to continue working or searching, or to stop and answer.

## Benchmark Shortlist

### [DABstep](https://huggingface.co/blog/dabstep)

**Task and system flexibility**

Data analysis across files, documentation and business rules. We can change data inspection, code execution, planning, specialist delegation and result verification. Submissions are answers rather than prescribed action traces.

**Why include it**

Developed by **Adyen and Hugging Face** around industry workloads, with public evaluation and a leaderboard. A credible industry benchmark, although I would not claim adoption comparable to GAIA.

**Practical limitations**

Approximately **450 questions**. Local files and code execution keep infrastructure relatively simple. Domain coverage is concentrated in payments. ([huggingface.co][1])

### [SpreadsheetBench](https://github.com/RUCKBReasoning/SpreadsheetBench)

**Task and system flexibility**

Produce correctly modified workbooks. We can vary inspection tools, execution engines, planning, repair loops and checks before submission. Correctness is assessed through workbook results.

**Why include it**

**NeurIPS 2024 Datasets and Benchmarks track**. Questions originate from real Excel forums, with multiple test cases per instruction.

**Practical limitations**

**912 original tasks; 400 in the later Verified subset.** Requires spreadsheet execution and recalculation infrastructure, but no mandatory live web search. Keep versions distinct. ([proceedings.nips.cc][2])

### [GAIA](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25ae35b5b1738d80f1f03a8713e405ec-Abstract-Conference.html)

**Task and system flexibility**

General assistant tasks involving research, files, calculation and sometimes multimodal inputs. The system chooses how to reach the answer. Suitable for comparing single-agent and multi-agent designs.

**Why include it**

**ICLR 2024**, with an established public leaderboard accepting system outputs. Its breadth is particularly useful for avoiding optimization around one task type.

**Practical limitations**

**466 questions overall.** Web dependencies and multimodal cases complicate reproducibility. A text-only experiment must be labelled as a subset. ([proceedings.iclr.cc][3])

### [SealQA](https://arxiv.org/abs/2506.01062)

**Task and system flexibility**

Answer questions despite misleading or conflicting search evidence. We can change query strategies, evidence tracking, source verification, delegation and stopping.

**Why include it**

**ICLR 2026** and independent inclusion in **Kimi and Qwen** evaluations. A strong reason to retain it under your credibility criterion.

**Practical limitations**

**111 Seal-0 questions; 254 Seal-Hard questions, including Seal-0.** Small-model scores can cluster near zero. Live search and changing answers require version control. ([arxiv.org][4])

### [τ²-Bench](https://proceedings.mlr.press/v306/barres26a.html)

**Task and system flexibility**

Resolve customer-service tasks through conversation and state-changing tools. We can replace the agent’s controller, internal organization, memory and verification while preserving the simulated user and domain rules.

**Why include it**

**ICML 2026**. Also included in major model evaluations, including Qwen3.5. Adds interactive action and communication, rather than another answer-only search task.

**Practical limitations**

The user simulator consumes additional inference. It tests cooperation with a user, **not inherently cooperation among multiple AI workers**. ([proceedings.mlr.press][5])

### [LongMemEval](https://github.com/xiaowu0162/LongMemEval)

**Task and system flexibility**

Answer questions using accumulated conversation history, including temporal reasoning, knowledge updates and abstention. We can replace the memory representation, update process, retrieval and answering system. The official repository explicitly supports testing your own system.

**Why include it**

**ICLR 2025**, plus independent memory-system evaluation by **ProsusAI**. Stronger evidence of practical use than merely proposing a memory benchmark.

**Practical limitations**

**500 questions.** The smaller standard setting contains roughly **115K history tokens per question**. Ingestion must be counted. Much of the evidence conversation is simulated and human-edited, so this is a controlled memory test. ([proceedings.iclr.cc][6])

## References

[1]: https://huggingface.co/blog/dabstep?utm_source=chatgpt.com "DABStep: Data Agent Benchmark for Multi-step Reasoning"

[2]: https://proceedings.nips.cc/paper_files/paper/2024/hash/ac840df270ac537dd74530a15c332684-Abstract-Datasets_and_Benchmarks_Track.html?utm_source=chatgpt.com "SpreadsheetBench: Towards Challenging Real World Spreadsheet Manipulation"

[3]: https://proceedings.iclr.cc/paper_files/paper/2024/hash/25ae35b5b1738d80f1f03a8713e405ec-Abstract-Conference.html?utm_source=chatgpt.com "GAIA: a benchmark for General AI Assistants"

[4]: https://arxiv.org/html/2506.01062v3?utm_source=chatgpt.com "SealQA: Raising the Bar for Reasoning in Search-Augmented Language Models"

[5]: https://proceedings.mlr.press/v306/barres26a.html?utm_source=chatgpt.com "$τ^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment"

[6]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html?utm_source=chatgpt.com "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"


### Audit 1. 
The ones above are not good enough i feel. 
thinking of tau square, browse comp plus, DABstep , MemoryBench 
StateBench,  followed by something that covers all. 

These ones however seem too much invested in one domain. Perhaps a hierarchy is better ? (we can keep some important/quick ones for iterations) include other domains like law or finance into this, which will be used later for end evals etc. 

GDPval-AA v2.1, AA briefcase engineering 
Agents' Last Exam (ALE) 
MedAgentBench (or PhysicianBench)
Agents last Exam - like a final boss ? 

Harvey law

wand r benchmark
AA briefcase v1.1 
remote labor work 
AA LCR 1.1
DeepSearch QA 
Diligence Bench 
Job Bench
tau square
Dolphin bench. 


## Main benchmarks

| Domain | Benchmark | What it tests and why we keep it | Grading and external dependencies |
|---|---|---|---|
| Payments analytics | [DABstep](https://huggingface.co/datasets/adyen/DABstep) | Combine transaction data and business rules to compute an answer. Good for testing data inspection, code execution, and calculation checks. | **No LLM judge.** The labeled development set can be scored locally. Official hidden-test scoring uses the benchmark service. |
| Research and retrieval | [BrowseComp-Plus](https://aclanthology.org/2026.acl-long.1023/) | Find evidence in a fixed web corpus. Evidence labels help diagnose retrieval and stopping failures. | **Local LLM judge.** The reference answer grader is Qwen3-32B. Search runs locally. |
| Continual memory | [MemoryBench](https://proceedings.mlr.press/v306/ai26e.html) | Use feedback from earlier interactions to improve on later tasks. Replay gives competing memory systems the same history. | **No external LLM judge needed** with replay and the original automatic metrics. |
| Telecom support | [τ²-Bench Telecom](https://proceedings.mlr.press/v306/barres26a.html) | Troubleshoot mobile service with a user who can also take actions. Tests when to ask, act, and verify resolution. | **No LLM judge for completion.** The reference setup uses GPT-4.1 as the user simulator. |
| Healthcare conversations | [HealthBench](https://openai.com/index/healthbench/) | Respond to healthcare conversations. Tests accuracy, communication, and handling of missing information. | **Hosted LLM judge in the reference setup.** GPT-4.1 grades against physician-written rubrics. |
| Professional work across sectors | [GDPval, public gold set](https://huggingface.co/datasets/openai/gdpval) | Produce deliverables across 44 occupations. Use for a broad transfer check after developing the harness. | **Hosted LLM judges in GDPval-AA.** Use that automated protocol or report an alternative automated grader separately. |

## Supplementary benchmarks

| Domain | Benchmark | When we would use it | Grading and external dependencies |
|---|---|---|---|
| Multi-hop retrieval and reasoning | [FRAMES](https://aclanthology.org/2025.naacl-long.243/) | Compare normal retrieval with a run that supplies the gold Wikipedia articles. Helps identify whether the failure was in finding or combining evidence. | **LLM answer judge in the published setup.** The paper used Gemini 1.5 Pro. Retrieval can run over a local Wikipedia snapshot. |
| General assistant work | [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) | Check whether the harness can combine browsing, file inspection, and calculations on unfamiliar tasks. | **No LLM judge needed for standard short-answer scoring.** Some tasks require live web access. |
| Procedure reuse in enterprise workflows | [STATE-Bench, Agent Learning Track](https://github.com/microsoft/STATE-Bench) | Test whether agents can retrieve and adapt procedures from prior trajectories in travel, shopping, and support. | **Mixed grading.** State changes can be checked programmatically. Some tasks and UX scoring use LLM judges. A user simulator adds model calls. |
| Legal work | [Harvey Legal Agent Benchmark](https://www.harvey.ai/blog/introducing-harveys-legal-agent-benchmark) | Use for a specialist transfer test if we want to make a claim about legal research or drafting. | **Hosted LLM judges in Harvey LAB-AA.** Use the automated protocol. |