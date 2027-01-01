"""Measure actual tensor payload, including scales/minima. No model or GPU required."""
import time
import torch
from kvlab.tiers.codecs import Codec, KIVICodec


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    # Stream 28 layers to bound peak RAM. Each has 32,768 tokens, 4 KV heads,
    # 128 channels per head, 128-token blocks, and 32-channel value groups.
    raw = packed = 0
    error = energy = 0.0
    codec = KIVICodec(bits=4, vgroup=32)
    start = time.monotonic()
    for _ in range(28):
        k, v = torch.randn(2, 256, 4, 128, 128, dtype=torch.bfloat16)
        raw += Codec.nbytes(Codec().encode(k, v))
        payload = codec.encode(k, v)
        packed += codec.nbytes(payload)
        for original, restored in zip((k, v), codec.decode(payload), strict=True):
            assert restored.shape == original.shape and restored.dtype == original.dtype
            assert torch.isfinite(restored).all()
            error += (original.float() - restored.float()).square().sum().item()
            energy += original.float().square().sum().item()
    print(f"bf16_bytes={raw} packed_bytes={packed} savings={1-packed/raw:.3%} "
          f"relative_RMSE={(error/energy)**0.5:.5f} elapsed_s={time.monotonic()-start:.2f}")


if __name__ == "__main__":
    main()
