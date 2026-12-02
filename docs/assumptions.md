# What the bounds assume

A lower bound is only as good as what it leaves out. This page lists every
assumption behind the numbers `rooflinebound` reports, and which way each one
errs. Anything that could make a reported bound *wrong* (rather than merely
loose) is called out.

## Hardware

- **Peak rates.** Compute uses the dense (no 2:4 sparsity) tensor-core peak of
  the operator's dtype; memory uses peak HBM bandwidth; the interconnect uses
  half the bidirectional NVLink figure per direction. Real kernels reach less,
  so this only loosens the bound.
- **Spec values are inputs.** A bound is conditional on the spec it was
  computed with. Every spec field says whether it is vendor-published
  (OFFICIAL), from a third party, or supplied by the user. If a value is too
  low (say bandwidth understated), a bound computed from it can be wrong.
- **Memory capacity** is what the device exposes. Memory bounds such as
  `KV pool ≤ capacity − weights` take it as an upper limit.

## Memory

- **Weights** are counted tensor by tensor from the checkpoint inventory, and
  are exact for the stated layout.
- **The layout** (what TP splits and what it replicates, how EP and PP place
  layers) is spelled out in `src/rooflinebound/parallel.py`. Engines may differ.
- **KV cache layout.** With a launch command (`-- sglang serve ...`), the
  engine's exact layout is used. SGLang's DSA pool with an fp8 cache stores,
  per token and layer, the 512-element latent in fp8, one fp32 scale per 128
  elements, and the 64-element rope key in bf16: 656 bytes. Each indexer layer
  adds a 128-byte fp8 key and a 4-byte scale. Without a launch command,
  `--kv-dtype` / `--index-kv-dtype` give a uniform layout: every element at
  one width, with no scales. No real format is smaller than that, so counts
  derived from the pool stay upper bounds, only looser.
- **Runtime memory** (activations, CUDA graphs, workspaces, fragmentation) is
  not derivable from a config. Without `--reserve-gb` it is taken as zero, and
  the results are labelled BOUND (upper). With `--reserve-gb`, or with SGLang's
  `--mem-fraction-static f` (read as a reserve of `(1 − f)` × device memory),
  they are labelled ASSUMED.
- **Linear-attention state (KDA).** It is fixed per sequence, whatever its
  length, and is split across TP by head. Concurrency divides the KV pool by
  each request's KV plus its state. The state's dtypes follow the engine:
  SGLang keeps the recurrent state in fp32 and the conv window in bf16, unless
  `--mamba-ssm-dtype` says otherwise.
- **Vision towers** are counted as resident weights: replicated on every rank,
  as SGLang runs Kimi-K3's tower data-parallel. `--language-only` drops them.
  Text-only passes never read them.
- **GQA KV heads.** Tensor parallelism splits KV heads. With more ranks than
  KV heads, each rank keeps one (SGLang's `get_num_kv_heads`), so the `k_proj`
  and `v_proj` weights and the cache are replicated rather than split further.
- **Running-request cap.** An engine's `--max-running-requests` caps the batch
  that decode throughput is bounded at.

## Time

- **Overlap.** A pass takes at least the largest of its total compute time,
  its total HBM time and its total interconnect time. This allows every
  operator to overlap perfectly with every other, so it holds for any schedule.
  The per-operator sum shown by `--ops` is tighter, but it assumes operators
  never overlap, so it is not reported as a bound.
- **FLOPs** are the standard `2·M·N·K` per matmul, plus attention over exactly
  the attended (query, key) pairs. Elementwise work (norms, activations,
  softmax, top-k selection, RoPE) is omitted. That loosens the bound.
- **Fast matrix multiplication** (Strassen-like algorithms) is assumed unused,
  as it is on tensor cores.
- **Compute precision.** By default each operator computes in its storage
  dtype: an fp8 weight runs at the fp8 peak and a bf16 weight at the bf16
  peak, and attention runs at the KV dtype's peak. An implementation that
  re-quantizes bf16 tensors to fp8 on the fly could beat this, *so the default
  bound could be wrong for such an implementation.* With `--strict`, every
  operator runs at the device's fastest tensor rate, and the bound holds
  however precision is chosen. A default report notes every figure that
  `--strict` would lower by more than 0.5%. Decode is HBM-bound and is
  usually unaffected; long prefill with a bf16 KV cache is (GLM-5.3 on H20,
  32k prompt: TTFT ≥ 2,300 ms by default, ≥ 1,810 ms with `--strict`).
- **KDA recurrence** is counted at `4 x head_dim^2` FLOPs per token and head: the
  state read-out and the rank-one update, which both the recurrent and the
  chunked algorithms perform. Each sequence's state (MBs per layer) cannot stay
  on chip between steps, so it is read once and written once per pass.
- **Weight-only fp4** (Kimi-K3's MXFP4 experts, bf16 activations) follows the
  storage-dtype rule and is computed at the fp4 rate. That is optimistic, so the
  bound stays valid.
- **HBM traffic** counts only what must move:
  - weights, once per pass (a GPU's shard is far larger than on-chip cache);
    the embedding table is excluded, since only the looked-up rows are read;
  - cached KV that attention or the indexer must see, once per sequence;
  - new KV, written once.

  Activations are excluded because a fused kernel could keep them on chip.
  Leaving traffic out loosens the bound.
- **Top-k sparse attention (DSA).** Each query attends `min(position + 1, topk)`
  keys. The indexer scores every earlier key, but only for queries that have
  more than `topk` of them. "Shared" layers reuse another layer's selection and
  score nothing. For HBM traffic, a pass reads at least the keys its last query
  attends, beyond the new tokens.
- **MLA.** Both the absorbed form (attention in latent space) and the expanded
  form (decompress keys and values) are valid ways to compute attention. The
  bound takes whichever is cheaper for the pass.
- **Communication.** Each tensor-parallel all-reduce of `N` bytes needs every
  rank to receive at least `(p − 1)/p · N`. Latency per message is not counted.
  The final logits gather is omitted.
- **Expert parallelism.** EP = TP with tensor-parallel attention: hidden states
  are already on every rank, each rank runs its own experts, and the MoE output
  is all-reduced. The busiest rank does at least the average work.
- **Pipeline parallelism** is not modelled for time. PP > 1 is rejected.
- **Attention DP** is modelled for memory only; the latency bounds reject it.
  The memory layout assumes the SGLang defaults: no embedding replication, no
  all-to-all MoE backend, shared experts and dense FFN on the full TP. It is
  verified for the DeepSeek-family (GLM-5.x) and Qwen3 model files; models with
  linear attention or tensors outside the decoder stack (Kimi-K3) are rejected.

## Sustained capacity, SLA, fleet and cost

- **Requests per second.** Each request needs, whatever the schedule:
  - compute: the exact FLOPs of its prefill and of every decode token;
  - HBM: its KV reads and writes, plus its share of decode weight reads, which
    is `output × weights per step / B`;
  - interconnect: its all-reduce bytes.

  `B` is the largest batch the replica can hold: KV memory at the prompt
  length, the engine's running-request cap, or the batch a TPOT target allows,
  whichever is smallest. Weight reads during prefill are not charged, because
  a mixed batch can share them with decode. `QPS ≤ min over resources of
  rate / work`.
- **TPOT target.** The TPOT bound only grows with batch, so the largest batch
  meeting a target is found exactly. It is evaluated at the shortest decode
  context (the prompt, unless `--context` is given), which is the most
  permissive.
- **TTFT target.** It is reported as *cannot be met* when the TTFT bound
  already exceeds it. Otherwise it is only *not ruled out*, since queueing is
  not modelled.
- **Fleet.** Replicas needed are `ceil(target / QPS bound)`. A layout-free
  bound counts total FLOPs per request at the fastest tensor rate.
- **Cost** uses your GPU-hour price, so it is ASSUMED. It is a lower bound
  because it is computed from the throughput upper bound.
- **MTP** is not modelled for these figures yet. They are refused rather than
  given without it.

## Calibration (ESTIMATE)

- `calibrate` divides a measurement into its bound: `efficiency = bound / measured`. A
  measurement below the bound is rejected rather than saved.
- An estimate is a bound divided by an efficiency (or a throughput bound multiplied by
  it). It is never a bound, and is labelled ESTIMATE with the conditions it was measured
  under.
- Efficiency is not constant. At small batch, fixed per-step costs that the bound leaves
  out (kernel launches, synchronization) dominate, so an efficiency measured at batch 1
  understates what larger batches reach. The nearest stored point by batch and context
  is used, and the report says when conditions differ.
- Calibrations are stored only on the user's machine.

## Benchmark results (`ingest`)

- The duration of a run is bounded below by the per-request work of its
  completed requests (as for sustained capacity) and, with a concurrency limit
  `C`, by the sum of their single-request latency bounds over `C`. Failed
  requests are left out, which only weakens the bound.
- Decode weight reads are shared by at most the KV-limited concurrency at the
  shortest prompt, the engine's running-request cap and the client's
  concurrency, whichever is smallest.
- Lengths are the client's token counts. A server that adds a chat template or
  special tokens does slightly more work than counted, so the bounds stay valid.
- Measured times include the client, the network and HTTP. That lowers the
  efficiency a little but never makes it exceed 1.
- Prefix-cache hits and speculative decoding let a server beat the bounds. Any
  measurement faster than its bound is reported, not used. Runs with MTP and
  attention DP are refused.

## Server metrics (`ingest --metrics`)

- Server metrics are measurements, not bounds. Counters are differenced between
  the last sample at or before a run's start and the first at or after its end,
  so a coarse sampling interval widens the window slightly; gauges are averaged
  over the samples inside it.
- Windows come from the benchmark client's clock: run the scraper on the same
  host, or clock skew misaligns them.
- Mean decode batch = (generation tokens − requests) / decode steps: each
  request's first token comes from prefill. Mixed prefill-decode steps
  (`--enable-mixed-chunk`) overstate it.
- The TPOT bound at the mean batch is not a strict bound on a run whose batch
  varies, and is labelled ASSUMED.

## Tuning advice (HEURISTIC)

- Which rule fires is a judgement, so advice is labelled HEURISTIC even though
  its predictions are bounds (or ASSUMED where a runtime reserve enters).
- Predictions come from the edited launch command, parsed and computed like
  the original: they say what the change does to the bounds, not to measured
  throughput. A higher bound is headroom to measure, not a promise.
- KV-admitted counts use a request's length at the end of its decode (prompt +
  output), the most demanding point of its life.

## Routing (EXPECTED)

The weight bytes of routed experts depend on how tokens are routed. The value
reported assumes uniform, independent routing: an expert is missed by all `T`
tokens with probability `(1 − k/E)^T`. The range printed with it runs from the
most concentrated routing (every token picks the same `k` experts) to the most
spread out (`min(E, k·T)` experts touched). Only the low end of the range
holds whatever the routing.

## MTP

Draft tokens per step and their acceptance rates are user inputs. The step
time (one verify pass with `1 + k` tokens per sequence, then `k` single-token
MTP passes) is a bound. Time per output token divides that step time by the
expected tokens per step, `1 + Σ_i Π_{j≤i} p_j`, so it is ASSUMED.

## Not modelled

The following are not modelled. Where a feature can only add time, leaving it
out keeps the bounds valid.

- queueing
- scheduling and prefill/decode interference
- kernel launch and synchronization overheads
- per-layer fixed latency
- disaggregated prefill
- KV offload
- multimodal inputs
