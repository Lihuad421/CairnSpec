# Reproduction notebook

## 1. What was measured

The experiment compares five local policies using the same manual FP32 target, tokenizer, prompt template, stop IDs and cap. No auxiliary language model runs. All tests use a single request at a time. [Environment](evidence/environment.json) records a Windows laptop with an i9-13900H and four Torch CPU threads for timing. Other local experiments ran concurrently, frequency scaling was enabled, and core affinity was uncontrolled. Treat timing as a measurement on this machine.

| Name | Proposal and feedback |
| --- | --- |
| `serial` | One pending row per forward |
| `lookup` | Most specific, then most recent match of length ≥2, a single chain |
| `prior` | Multiple suffix hypotheses and a fixed prior, measured width cost |
| `immediate` | Same tree search, only the current verified block supplies labels |
| `adaptive` | Carries unresolved labels across verification rounds |

[SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) are pinned in the [asset manifest](cairnspec/assets.json). The runtime uses a single user turn. The Qwen3 template closes an empty thinking block. The comparison keeps that template fixed across policies.

The editing and evidence prompts use disjoint, deterministically sampled passages from [SQuAD 1.1 development data](https://rajpurkar.github.io/SQuAD-explorer/). Editing asks for one punctuation change. Evidence asks for a quoted sentence. Math uses test questions from [GSM8K](https://github.com/openai/grade-school-math). No reference answers enter prompts. Neither source measures task accuracy in this experiment. See [case selection](cairnspec/workload.py) for exact prompts and SHA-256 ordering. Runtime assets and upstream licenses stay with their publishers.

## 2. Reproduce

Run from a checkout. Extra dependencies for the eager parity check are optional. Use the tested environment for numerical replication. Kernels, compiler dispatch and OS load can change timing even on the same CPU.

```bash
python -m pip install ".[reference,server,test]"
cairnspec fetch smol qwen tasks
cairnspec --model smol --threads 2 check --out runs/smol-parity.json
cairnspec --model qwen --threads 2 check --out runs/qwen-parity.json
cairnspec --model smol profile --out runs/smol-profile.json
cairnspec --model qwen profile --out runs/qwen-profile.json
cairnspec --model smol bench --profile runs/smol-profile.json --per-group 10 --repeats 3 --max-tokens 48 --out runs/smol
cairnspec --model qwen bench --profile runs/qwen-profile.json --per-group 6 --repeats 3 --max-tokens 48 --out runs/qwen
cairnspec audit runs/smol
cairnspec audit runs/qwen
```

The profiler samples widths 1–12 at KV lengths 48, 192 and 448. One warm-up block is discarded and seven shuffled blocks are retained. It measures the model forward plus argmax and rollback. The policy uses this proxy rather than assuming each extra row costs a constant. Use a fresh output directory when changing profiles. Benchmark resume checks the run manifest and completes missing method blocks.

## 3. Paired decode results

For each prompt and method, take the median time across three repeats. The speed ratio is the sum of serial medians divided by the sum of method medians. A 3,000-draw paired prompt bootstrap gives the descriptive 95% intervals. Durations start after prompt prefill and end after the final block, including ranking and publication. TTFT covers prefill and time to the first verified **block**. Tokenization, allocation, checkpoint loading and network transport are excluded. Throughput uses total tokens divided by total measured decode time, so its ratio need not equal the paired statistic.

| Target | Mode | Decode ratio [95%] | Tokens/call | Rows/call | Tokens/s | TTFT p50 / p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Smol | serial | 1.00 | 1.00 | 1.00 | 25.17 | 278 / 464 |
| Smol | lookup | 1.79 [1.45, 2.30] | 2.03 | 3.44 | 44.54 | 267 / 420 |
| Smol | prior | 1.70 [1.38, 2.19] | 2.18 | 4.76 | 42.99 | 292 / 444 |
| Smol | immediate | 1.72 [1.40, 2.17] | 2.20 | 4.64 | 42.90 | 286 / 472 |
| Smol | adaptive | 1.68 [1.37, 2.16] | 2.20 | 4.58 | 42.86 | 291 / 460 |
| Qwen | serial | 1.00 | 1.00 | 1.00 | 6.59 | 975 / 1,379 |
| Qwen | lookup | 2.33 [1.70, 3.68] | 2.59 | 3.51 | 15.45 | 990 / 1,445 |
| Qwen | prior | 2.44 [1.82, 3.68] | 2.75 | 4.34 | 15.94 | 979 / 1,460 |
| Qwen | immediate | 2.42 [1.82, 3.65] | 2.71 | 4.24 | 15.71 | 995 / 1,535 |
| Qwen | adaptive | 2.27 [1.67, 3.49] | 2.71 | 4.26 | 15.10 | 1,020 / 1,444 |

| Adaptive / serial | Editing | Evidence | Math |
| --- | ---: | ---: | ---: |
| Smol, 10 cases per group | 4.16× | 1.63× | 1.06× |
| Qwen, 6 cases per group | 5.74× | 4.49× | 1.17× |

The Smol math interval spans 1×. Exact copying often favors a simple chain. More branches incur extra projection, vocabulary scoring and planning work. A win in the number of calls is not sufficient evidence of a wall-clock win. This experiment does not compare against production inference servers or GPU kernels.

All 450 Smol and 270 Qwen records match their serial output fingerprints within model and prompt. None needed the greedy near-tie replay. For a failed match the reporting code withholds the speed ratio and names the case. [Smol measurements](evidence/smol/measurements.csv) · [Qwen measurements](evidence/qwen/measurements.csv) · [Smol summary](evidence/smol/summary.json) · [Qwen summary](evidence/qwen/summary.json). Run `python tools/figure.py` to regenerate the README chart.

## 4. Does delayed feedback actually improve calibration?

A second study uses different source IDs, fresh serial responses and a 64-token cap. At each decision boundary, a fixed prior chooses the logging tree. Each estimator sees exactly the same accepted block. Future tokens are used offline for scoring, while the learning ledger can read only tokens published so far. The total label count must agree exactly with the offline oracle. This study was designed after the timing study.

```bash
cairnspec --model smol feedback --profile runs/smol-profile.json --per-group 16 --out runs/feed-smol
cairnspec --model qwen feedback --profile runs/qwen-profile.json --per-group 8 --out runs/feed-qwen
```

The Brier score is squared error on conditional child-set membership. Lower is better. Observations can overlap, so the bootstrap unit is a prompt.

| Target | Prompts | Scorable labels | Recovered later | Prior | Immediate | Delayed | Delayed − immediate, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Smol](evidence/smol/scores.json) | 48 | 3,317 | 1,005 | .11555 | .11613 | .11656 | [−.00114, .00201] |
| [Qwen](evidence/qwen/scores.json) | 24 | 1,431 | 333 | .11404 | .11277 | .11312 | [−.00035, .00123] |

Delayed labels increase supervision. Both intervals include zero and the point estimates slightly favor immediate updates. A prior-vs-delayed comparison of expected block-length MAE gives 0.867 vs 0.794 tokens on Smol and 0.980 vs 0.892 on Qwen. The immediate-only policy has still lower MAE on both. Shared suffix evidence and short requests are plausible explanations that need separate tests.

## 5. Kernel checks

```bash
python tools/build_kernel.py build/attention.so
python tools/kernel_bench.py build/attention.so runs/kernel1.json --threads 1
python tools/kernel_bench.py build/attention.so runs/kernel4.json --threads 4
cairnspec --kernel build/attention.so --model qwen --threads 2 check
```

In 18 shapes per thread setting the largest absolute attention difference was below `5.1e-7`. Each measurement compares the local single-thread kernel against PyTorch SDPA including KV head replication. It isolates attention, excluding linear layers. At four Torch threads, the native path won on all six one-row cases and lost on all six 12-row cases. The main study uses PyTorch throughout. [One thread](evidence/kernels/kernel-1.json) · [Four threads](evidence/kernels/kernel-4.json).

Three prompts per checkpoint also compare all final logits with Hugging Face Transformers eager execution, including a noncontiguous fork. All top-1 IDs agreed. Maximum observed absolute logit differences were below `6e-5` across both attention paths. [Smol reference](evidence/smol/parity.json) · [Smol native](evidence/smol/native.json) · [Qwen reference](evidence/qwen/parity.json) · [Qwen native](evidence/qwen/native.json).
