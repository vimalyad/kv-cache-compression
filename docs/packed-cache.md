# Packed KV payload at 32,768 tokens

Run from the repository root with CPU PyTorch installed.

    PYTHONPATH=src python scripts/packed_cache.py

The script streams 28 synthetic layers of Gaussian BF16 keys and values, with four KV heads and 128 channels each. The KIVI-style codec packs four-bit codes, grouping keys across 128 tokens and values across 32 channels. Tensor bytes include FP16 minima and scales. Each block is decoded to check shape, dtype, finiteness and reconstruction error.

|Representation|Bytes|MiB|
|---|---:|---:|
|BF16|1,879,048,192|1,792|
|Packed INT4 and metadata|543,162,368|518|

Three seeded runs with PyTorch 2.6.0 on ARM64 CPU yielded 71.094% fewer payload bytes and 0.08851 relative root mean square error. These totals sum tensor storage across layers. They exclude allocator overhead, model weights, Python objects and temporary buffers. They do not measure peak GPU memory or inference latency. The Qwen retrieval experiment in the README separately uses simulated quantization.
