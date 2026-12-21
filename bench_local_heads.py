#!/usr/bin/env python3
"""Task 1: Local-heads sweep microbenchmark for fused_vit_neox_rope on H800 NVL.

Sweeps:
  H_Q = H_K in [1, 2, 4, 8, 16]
  D in [72, 80]
  S in [256, 1024, 4096, 16384]
  B = 1, dtype = bfloat16
  Strided packed QKV views: (S, B, 3 * H * D) -> (B, S, 3, H, D)
  Baseline: einops.rearrange + contiguous() + ApplyRotaryEmb(enforce_enable=True)
  Fused: fused_vit_neox_rope(qkv[:, :, 0], qkv[:, :, 1], cos, sin)
  Timing: CUDA Graph + Cold-L2 (256 MB flush)
"""
import os
import einops
import torch
import triton
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.kernels.triton.fused_vit_rope import fused_vit_neox_rope
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb


def bench_cg(fn, warmup=8, iters=40):
    l2 = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            out = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2.zero_()
        st[i].record()
        g.replay()
        en[i].record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) for a, b in zip(st, en))
    return ts[len(ts) // 2] * 1000.0, out  # us


def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__} | CUDA: {torch.version.cuda}")
    with set_current_vllm_config(VllmConfig()):
        apply_rot = ApplyRotaryEmb(enforce_enable=True).to(device)
    print(f"ApplyRotaryEmb forward_method: {apply_rot._forward_method.__name__}")

    B = 1
    print("\n| H | D | S | Baseline us | Fused us | Speedup | Max Abs Diff |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    regressions = []
    with torch.inference_mode():
        for H in [1, 2, 4, 8, 16]:
            for D in [72, 80]:
                for S in [256, 1024, 4096, 16384]:
                    torch.manual_seed(0)
                    x_qkv = torch.randn(S, B, 3 * H * D, device=device, dtype=dtype)
                    ang = torch.randn(S, D // 2, device=device, dtype=torch.float32)
                    cos = torch.cos(ang).to(dtype)
                    sin = torch.sin(ang).to(dtype)

                    def base_fn():
                        qkv = einops.rearrange(
                            x_qkv,
                            "s b (three head head_dim) -> b s three head head_dim",
                            three=3,
                            head=H,
                        )
                        qk_r = einops.rearrange(
                            qkv[:, :, :2],
                            "b s two head head_dim -> (two b) s head head_dim",
                            two=2,
                        ).contiguous()
                        qk_rot = apply_rot(qk_r, cos, sin).view(2, B, S, H, D)
                        return qk_rot.unbind(dim=0)

                    def fused_fn():
                        qkv = einops.rearrange(
                            x_qkv,
                            "s b (three head head_dim) -> b s three head head_dim",
                            three=3,
                            head=H,
                        )
                        return fused_vit_neox_rope(qkv[:, :, 0], qkv[:, :, 1], cos, sin)

                    t_base, (q0, k0) = bench_cg(base_fn)
                    t_fused, (q1, k1) = bench_cg(fused_fn)
                    max_diff = max((q0 - q1).abs().max().item(), (k0 - k1).abs().max().item())
                    sp = t_base / t_fused
                    print(f"| {H} | {D} | {S} | {t_base:.1f} | {t_fused:.1f} | {sp:.2f}x | {max_diff:.5f} |")
                    if sp < 1.0:
                        regressions.append((H, D, S, t_base, t_fused, sp))

    print(f"\nRegressions (speedup < 1.0x): {len(regressions)}")
    for r in regressions:
        print("  REGRESSION:", r)


if __name__ == "__main__":
    main()
