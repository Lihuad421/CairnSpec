# When does a pruned branch become evidence?

A candidate can be wrong, right, or still unobservable. This distinction matters because a branch scheduler chooses which predictions to verify. Training only on the chosen width gives thin branches less opportunity to acquire labels.

## A worked transition

Suppose the accepted sequence ends in `A`, with the KV prefix ending one token earlier. Two previous suffix matches propose `A → B → D` and `A → C → E`. The width budget fits only rows `A` and `B`.

1. The target predicts `C` from `A`. Publish KV for `A`, discard the staged row for `B`, emit `C` and leave it pending. The root's child set contained `C`, so this is a positive label, even though the scheduled branch missed.
2. A later round emits `E`. The earlier probe, still at `C` in the original trie, now records a second hit. A later token different from `E` would have recorded a miss.
3. There is no label for `B → D` because that parent never occurred. If the request ended after `C`, the continuation would stay unscored. Re-running lookup on the longer prefix would leak future information into the candidate set.

The [ledger](cairnspec/draft.py) stores the proposal at prediction time and a cursor. It consumes only accepted target tokens, on a single realized path, once per probe. Multiple probes may describe overlapping suffixes. Their labels are correlated. The shrinkage rule is an empirical predictor, not a calibrated Bayesian credible interval.

## What the verifier is allowed to see

For a prefix of length `p` and a candidate row `j`, its RoPE position is `p + depth(j)`. Its visible keys are all prefix rows plus the inclusive ancestor path to `j`. Siblings share positions but have disjoint suffix visibility. A plain triangular mask would leak earlier siblings. The test suite enumerates every branch of randomly generated trees and compares both logits and committed KV with independent full-prefix forwards.

The cache stores `[layer, K/V, kv_head, capacity + slack, head_dim]`. An exclusive reservation stages one tensor pair per layer. Commit records a single leaf. Publishing waits for a clean context-manager exit, gathers its path before scattering into the tail, then advances one length fence. Dropped rows remain physically allocated and logically invisible. This is rollback of visibility, not a secure memory wipe. Views from a reservation are private to the inference path.

Let the root be `a` and suppose the verifier emits `b, c, d` after visiting rows `a, b, c`. Exactly three rows get published and `d` is pending. Thus the invariant

```text
published KV length = prompt tokens + generated tokens - 1
```

holds after prefill and every successful round, including early EOS. The KV allocation in bytes is

```text
4 × 2 × layers × KV heads × head dimension × (prompt + output limit + width - 2)
```

for the FP32 runtime. The memory admission check excludes the model, temporary attention buffers, tokenization, Python objects and the allocator's own overhead.

## Why target-only sampling works here

At each visited row, the next token comes from the target logits. Greedy ties use the first maximum. For positive temperature, inverse-CDF sampling uses a uniform variate indexed by the **absolute output offset**, with token IDs in ascending order. A candidate hit determines only whether the next target row is already available. A miss ends this round and leaves that emitted token pending.

In exact arithmetic, induction on the output offset gives the same conditional distribution and the same sample path as serial decoding under the same random tape. No draft probability enters the sampler. In finite precision, different GEMM shapes or attention kernels can perturb the logits. The optional greedy guard replays the root serially after a small visited top-two margin. It cannot bound all accumulated error and does not address stochastic CDF boundaries. Always check actual output hashes on the deployment hardware.

## Cost-aware selection

Each trie edge carries a vote derived from match length and rank. A bucket identifies whether votes mostly come from generated text, an anchor length range, a depth range and a fan-out group. The event is “the next target token is in the offered set.” With prior `p0`, strength `s`, `h` hits and `n` resolved labels, the estimate is

$$
q=(s p_0 + h)/(s+n).
$$

Distribute `q` across the children in proportion to their votes. Starting at reach 1 for the root, multiply by these conditional masses along each path. A child can never have greater reach than its parent.

For any ancestor-closed selected set `S` with no stop token children, each visited row can emit exactly one token. By linearity of expectation the model predicts

$$
E[N(S)]=\sum_{j\in S} r_j.
$$

Sort all nodes by descending reach, breaking ties by construction order (parents first). Every prefix of this list is closed. For width `k`, no subset can have a larger sum than the top `k` entries. Scanning prefix sums divided by measured cost therefore gives an exact optimizer **for this separable estimate and a width-only cost curve**. No claim follows about the quality of the estimated probabilities, true latency, or the optimal policy across future rounds.

With `m` proposed nodes and width limit `w`, reach propagation is linear, sorting is `O(m log m)` and the budget scan is `O(w)`. A request bounds the posting count, anchor length, match count and lookahead. The boolean visibility mask takes `O(w(p+w))` space. Each profile uses randomized width order, a discarded warm-up sweep, and interpolation between prefix lengths. Non-monotone timings are retained. The latency option excludes wider choices beyond its cap, but always permits one root for progress. It is a soft verification budget.

## Numerical and service boundaries

* Both architectures run explicit FP32 RMS normalization, rotary attention, grouped queries and gated feed-forward layers. Qwen3 also normalizes the query and key projections. Packed linear weights are assembled directly from local safetensors. No remote modeling code runs.
* The optional single-threaded C++ path iterates over groups directly. Each 64-key stripe updates a running max, rescales the denominator and weighted value sum, and skips invisible cells. Head strides may exceed the current length of a KV slice. Shape, layout, device and gradient checks precede the C ABI. Larger prefills use PyTorch.
* The broker admits by stream count and persistent KV bytes. One CPU lane rotates after one prompt chunk or one verification round. This provides request interleaving without cross-request attention or tensor batching. A full output window pauses that ticket. The terminal record always has a reserved slot.
* Timeouts are checked at scheduling boundaries. A running CPU operation cannot be interrupted mid-kernel. Cancellation before publication rolls back the reservation. Cancellation after publication can suppress the outgoing block and retires the entire stream. Streaming delivery has no reconnect protocol.

## Prior work

[Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) studies exact acceleration with a draft distribution. [SpecInfer](https://arxiv.org/abs/2305.09781) develops tree verification. [SuffixDecoding](https://arxiv.org/abs/2411.04975) and [SAM Decoding](https://arxiv.org/abs/2411.10666) motivate exploiting text repetition. [D-cut](https://arxiv.org/abs/2607.14647) and [Cost-Aware Diffusion Draft Trees](https://arxiv.org/abs/2606.01813) address the cost of verification.

The question examined here is narrower. Can a frozen, request-local suffix proposal recover labels for paths excluded by a previous budget, and does the extra information improve decisions at matched prefixes? The [feedback experiment](EXPERIMENTS.md) measures both label recovery and forecast quality. These citations describe related ideas, not implementations benchmarked by this repository.
