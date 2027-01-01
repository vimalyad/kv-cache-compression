# KV cache compression

How much attention history can a transformer compress before it starts losing information? This project compares cache strategies on the same token sequences and measures the change in next-token distributions relative to a full-precision cache.

[Research paper](docs/paper/main.pdf) · [Recorded results](results/) · [Experiment scripts](scripts/) · [Tests](tests/)

## Read one experiment

The [Qwen2.5-7B-Instruct retrieval run](results/needle_Qwen2.5-7B-Instruct_1795635391.json) compares simulated INT4 quantization with and without centering. In this single-needle test, retrieval rose from 0 of 120 trials to 120 of 120 with centering enabled. The experiment compresses the prefill cache. It does not measure end-to-end inference speed.

For a different view of quality, compare the KL divergence of the compressed and baseline next-token distributions. Use the storage and latency experiments to evaluate memory savings and restore costs separately.

## What is covered

1. **Quantization**: per token INT8/INT4, KIVI style (keys per channel, values
   per token, full precision recent window), rotation based (TurboQuant /
   QuaRot style).
2. **Eviction**: sliding window, StreamingLLM (sinks + window), H2O, SnapKV,
   PyramidKV.
3. **Low rank**: Palu style SVD of the K/V projections.
4. **Cache chains / tiers**: a hot / warm / cold hierarchy like the ones real
   serving systems use (GPU HBM, CPU DRAM, disk), plus prefix reuse. We also
   look at what happens when each tier stores data at a different fidelity.
5. **Combinations**, e.g. eviction + quantization.

## Metrics

- KL(baseline || method) per token: mean, p99 and max, and how it grows with
  position
- top-1 agreement and answer "flips" on multiple choice tasks
- perplexity delta
- long context retrieval (needle in a haystack, passkey)
- per layer attention output error
- KV bytes, peak memory, prefill / decode throughput, TTFT for the tiered setups

## Layout

```
docs/literature.md   papers we are building on, with notes
docs/plan.md         experiment plan and research questions
docs/journal.md      running log of what was tried and what came out
src/kvlab/           library code (caches, metrics, eval harness)
scripts/             entry points for runs (local and on Daytona boxes)
results/             raw numbers (json/csv) from runs
```

## Setup

```
uv sync
uv run python -m kvlab.eval.kl --model Qwen/Qwen2.5-0.5B --method int8
```

[Packed payload benchmark](docs/packed-cache.md) measures the actual bytes of a 32,768-token synthetic cache including quantization metadata and checks the decoded tensors.
