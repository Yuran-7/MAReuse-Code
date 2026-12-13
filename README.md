# MAReuse: Computation Reuse for Efficient Multi-Agent LLM Inference

## Introduction

MAReuse reuses computation across agents in a feed-forward language model workflow. MAReuse-P reuses prompt KV caches and corrects selected prompt tokens at a filter layer. MAReuse-D drafts continuations from a sample-local suffix automaton, a role-aware cross-sample index, or a logits tree, then verifies the draft with the target model. The two methods can be enabled together. [Supplementary material](SupplementaryMaterial2027.pdf)

## Repository structure

```text
.
├── MyAgent/
│   ├── agents/          # Agent roles and final decision-maker
│   ├── graph/           # Workflow construction and execution
│   ├── llm/             # Prompt assembly and KV cache reuse
│   ├── models/          # Llama and Qwen2 model adapters
│   ├── prompt/          # Benchmark-specific prompt templates
│   ├── speculation/     # MAReuse-D and baseline decoders
│   ├── tools/           # Python execution and Wikipedia lookup
│   └── utils/           # Generation, timing and result recording
├── datasets/            # Bundled evaluation data and dataset loaders
├── experiments/
│   ├── GSM8K/           # Math reasoning
│   ├── HumanEval/       # Python code generation
│   ├── MMLU/            # Multiple-choice question answering
│   ├── arguments.py     # Shared command-line options
│   └── runner.py        # Graph execution, scoring output and tree calibration
├── requirements.txt
└── SupplementaryMaterial2027.pdf
```

## Environment setup

Use Linux, Python 3.10, and a CUDA GPU with BF16 support and enough memory for the checkpoint and KV cache. The reference environment uses an RTX 4090, PyTorch 2.11.0 and Transformers 4.57.1. The Llama and Qwen forward patches use this specific Transformers version. From the repository root, create and activate the environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Supply a local Hugging Face instruction checkpoint with its tokenizer and chat template. The release targets Llama-3.1-8B-Instruct and Qwen2.5-Coder-7B-Instruct. The latter uses the Qwen2 architecture. GSM8K and HumanEval can execute generated Python during reasoning or scoring. Run those tasks under an isolated, unprivileged account or container without sensitive files or credentials.

RACER requires a C++17 compiler. Build its extension once per checkout with the Python environment used to run the benchmarks.

```bash
python -m pip install Cython setuptools
(cd MyAgent/speculation/racer/automaton && python setup.py build_ext --inplace)
```

## Quick start

To try MAReuse on the first GSM8K question, replace the model path with your local checkpoint. This example uses one worker and one final decision-maker, with MAReuse-P for prefill and MAReuse-D for decoding.

```bash
bash experiments/GSM8K/run_gsm8k.sh --model /path/to/Llama-3.1-8B-Instruct \
    --kv-reuse mareuse-p --spec-decode mareuse-d --agents 2 --limit 1 \
    --output outputs/gsm8k-quickstart.jsonl
```

### Parameters

The benchmark scripts use greedy token selection, BF16 and eager attention. Choose the prefill and decoding strategies independently. Setting both to `none` runs the full-prefill, autoregressive baseline.

| Option | Purpose | Default |
|---|---|---|
| `--model PATH` | Local instruction checkpoint directory containing `config.json`, model weights and tokenizer. | Required |
| `--kv-reuse` | Prefill strategy. Choose `none`, `blend` (CacheBlend), `epic` or `mareuse-p`. | `mareuse-p` |
| `--spec-decode` | Decoding strategy. Choose `none`, `mareuse-d`, `recycling` (Token Recycling), `racer` or `samd`. | `none` |
| `--agents N` | Total number of agents, including the final decision-maker. Accepts 2–5. | 5 |
| `--data PATH` | Benchmark input with one JSON object per line. | Bundled dataset |
| `--limit N` | Evaluate the first N samples in file order. | All samples |
| `--max-new-tokens N` | Maximum number of tokens generated per agent. | 512 |
| `--output PATH` | Fresh `.jsonl` path for scored predictions. | Under `outputs/<benchmark>/<N>Agent/` |
| `--filter-layer N` | Zero-based decoder block for token selection with CacheBlend or MAReuse-P. | CacheBlend uses 1. MAReuse-P uses 6 for GSM8K and MMLU, 7 for HumanEval. |
| `--recompute-ratio R` | Fraction of candidate tokens to correct with CacheBlend or MAReuse-P, in `(0, 1]`. | 0.2 |
| `--epic-sink-token-count N` | Leading tokens to recompute per appended chunk with EPIC. | 16 |
| `--agent1-full` | Use full prefill for Agent 1 with CacheBlend or EPIC. | Off for CacheBlend and EPIC, always on for MAReuse-P |
| `--wiki-replay DIR` | MMLU only. Read saved Wikipedia lookups from `index_<row>.jsonl` files (zero-based). | Live lookups for the Wiki Searcher |

The shell scripts also accept `KV_REUSE`, `SPEC_DECODE` and `AGENTS` as environment defaults. Explicit command-line options take precedence.

<details>
<summary>Method settings and calibration</summary>

With `--kv-reuse mareuse-p`, Agent 1 runs a full prefill for each question and caches its response for downstream agents. Those agents apply filter-layer correction. MAReuse-P defaults to a 20% correction budget, with zero-based filter layer 6 for GSM8K and MMLU and 7 for HumanEval. Override these example settings with `--recompute-ratio` and `--filter-layer`. The filter layer numbering follows the decoder block indices.

With `--kv-reuse blend`, every agent uses CacheBlend by default, including Agent 1. This matches the two-agent GSM8K reference run and the MMLU comparison in Table C.2 of the supplementary material. At decoder block index 1, CacheBlend ranks candidate tokens by the L2 difference between current and cached value vectors. It selects the top 20%, includes the final prompt token, and keeps those positions for the remaining layers. Use `--filter-layer` and `--recompute-ratio` to change these defaults. Add `--agent1-full` to run a full prefill for the first agent and apply CacheBlend only to downstream agents.

With `--kv-reuse epic`, layer 0 selects the first 16 tokens of each chunk appended after the initial cached prefix, plus the final prompt token. Short chunks contribute all their tokens. Set `--epic-sink-token-count N` to change the per-chunk count. A count of 0 selects only the final token. EPIC works with every decoding option and supports `--agent1-full`.

Token Recycling (`recycling`) uses an 81-node draft tree and the top eight continuations per token. RACER (`racer`) combines 10-gram retrieval with token-transition candidates, with up to 64 draft nodes. SAMD (`samd`) proposes continuations from a dynamic suffix automaton and falls back to a 61-node tree. Each backend works with all four KV options.

MAReuse-D starts with an 81-node fallback tree. Its first 50 evaluated samples supply the verified paths used to choose a 61-node tree for subsequent samples. The warmup samples count towards the reported accuracy. A run with fewer than 50 samples exercises the initial tree. Keep the dataset order fixed when comparing runs because the global index carries information across samples.

</details>

### Run experiments

Each benchmark has a shell entry point and a bundled evaluation split. The runners read samples in file order.

| Benchmark | Samples | Bundled input |
|---|---:|---|
| GSM8K | 1,319 | [`gsm8k_all.jsonl`](datasets/gsm8k/gsm8k_all.jsonl) |
| HumanEval | 164 | [`humaneval-py.jsonl`](datasets/humaneval/humaneval-py.jsonl) |
| MMLU | 153 | [`mmlu_val_153.jsonl`](datasets/MMLU/mmlu_val_153.jsonl) |

The HumanEval file preserves the Python prompts and executable tests used in the experiments. The MMLU file includes 40 validation questions that replaced entries in the original 153-question sample. Its provenance fields identify those replacements. Workflows with a Wiki Searcher use live Wikipedia by default. To replay saved lookups, pass `--wiki-replay DIR` with a file named `index_<row>.jsonl` for each queried row (zero-based).

Run the full GSM8K split with MAReuse-P, try both methods on two HumanEval problems, or evaluate MAReuse-D on the full MMLU split. Each command starts a fresh process.

```bash
bash experiments/GSM8K/run_gsm8k.sh --model /path/to/Llama-3.1-8B-Instruct \
    --kv-reuse mareuse-p --agents 5 --output outputs/gsm8k-p.jsonl

bash experiments/HumanEval/run_humaneval.sh --model /path/to/Qwen2.5-Coder-7B-Instruct \
    --kv-reuse mareuse-p --spec-decode mareuse-d --agents 3 --limit 2 --output outputs/humaneval-pd.jsonl

bash experiments/MMLU/run_mmlu.sh --model /path/to/Llama-3.1-8B-Instruct \
    --spec-decode mareuse-d --agents 2 --output outputs/mmlu-d.jsonl
```

#### Results

Each invocation needs a fresh output filename. For an output named `run.jsonl`, the runner produces the following files.

| File | Contents |
|---|---|
| `run.jsonl` | One scored JSON object per sample, appended with two-space indentation across multiple lines, with node responses, correctness, running accuracy, `ttft`, `tokens_per_second` and `inference_time`. GSM8K also reports model-extracted and rule-extracted accuracy. |
| `run_config.json` | Benchmark, KV reuse and speculative decoding strategies, model and data names, workflow width and generation settings. |
| `run_tree.json` | The learned tree when a collaborative run completes its 50-sample calibration. |

In each scored sample, `ttft` sums the time to first token (seconds) for agents that generated a response after Agent 1, including the final decision-maker (ID 0). A two-agent run counts Agent 0, and a three-agent run counts Agents 2 and 0. MAReuse-P uses the sum of each included agent's prompt preprocessing time and model time to first token. Its TTFT excludes input cache preparation. `inference_time` measures the wall time of the entire graph invocation in seconds, excluding scoring and result writing.

Each sample records decode throughput as `tokens_per_second`. This divides the generated token count across all agents, including Agent 1, by their combined decode time plus any collaborative history commit time.

To read `run.jsonl`, decode successive JSON objects across line breaks. Input datasets use one JSON object per line.
