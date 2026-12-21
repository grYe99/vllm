#!/usr/bin/env python3
"""Task 1: Small local-head combined latency (RoPE + Attention) for Arm B (#51537) vs Arm C (#46).

Matrix:
  H in [2, 4] (simulating Qwen3-VL encoder TP8 / TP4)
  D in [72, 80]
  S in [1024, 4096, 16384]
  B = 1, dtype = bfloat16
  Backends: FLASH_ATTN (FA3 SM90) and FLASHINFER (cuDNN)

Constructs a dedicated MMEncoderAttention(num_heads=H, head_size=D, scale=D**-0.5)
and matching cu_seqlens / sequence_lengths / max_seqlen for every (backend, H, D, S)
so internal attention config strictly matches local TP partition dimensions.
Also prints full CUDA kernel names from torch.profiler for copy verification (Task 3.1).
"""
import os
import statistics

import einops
import numpy as np
import torch
import torch.nn.functional as F
import triton
from torch.profiler import ProfilerActivity, profile

from vllm.config import (
    CompilationConfig,
    LoadConfig,
    MultiModalConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.kernels.triton.fused_vit_rope import fused_vit_neox_rope
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.models.vision import get_vit_attn_backend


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


def arm_b_rope(x_qkv, cos, sin, H, apply_rot):
    qkv = einops.rearrange(
        x_qkv, "s b (three head head_dim) -> b s three head head_dim", three=3, head=H
    )
    qk = qkv[:, :, :2].flatten(2, 3)
    qk_rot = apply_rot(qk, cos, sin)
    q, k = qk_rot.unflatten(2, (2, -1)).unbind(dim=2)
    return q, k, qkv[:, :, 2]


def arm_c_rope(x_qkv, cos, sin, H, _apply_rot):
    qkv = einops.rearrange(
        x_qkv, "s b (three head head_dim) -> b s three head head_dim", three=3, head=H
    )
    q, k = fused_vit_neox_rope(qkv[:, :, 0], qkv[:, :, 1], cos, sin)
    return q, k, qkv[:, :, 2]


def build_metadata(attn_backend, S, H, D, device):
    # Match Qwen3-VL image sequence layout: 1K=1x1024, 4K=1x4096, 16K=4x4096
    if S == 16384:
        cu_np = np.array([0, 4096, 8192, 12288, 16384], dtype=np.int32)
    else:
        cu_np = np.array([0, S], dtype=np.int32)
    seq_lens = MMEncoderAttention.maybe_compute_seq_lens(attn_backend, cu_np, device)
    max_seqlen_val = MMEncoderAttention.compute_max_seqlen(attn_backend, cu_np)
    max_seqlen = torch.tensor(max_seqlen_val, dtype=torch.int32)
    cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
        attn_backend, cu_np, H * D, 1, device, fp8_padded_hidden_size=None
    )
    return cu_seqlens, max_seqlen, seq_lens


def run_backend(backend_name: str, device, dtype):
    class _Stub:
        def __init__(self, **kw): self.__dict__.update(kw)
        def __getattr__(self, n): return False if n.startswith(("is_", "use_", "disable_")) else None

    mm_cfg = MultiModalConfig(mm_encoder_attn_backend=backend_name)
    vllm_cfg = VllmConfig(load_config=LoadConfig(), compilation_config=CompilationConfig())
    vllm_cfg.model_config = _Stub(multimodal_config=mm_cfg, dtype=dtype, enforce_eager=False)

    rows = []
    kernel_dump_done = False

    with set_current_vllm_config(vllm_cfg), torch.inference_mode():
        apply_rot = ApplyRotaryEmb(enforce_enable=True).to(device)
        for H in [2, 4]:
            for D in [72, 80]:
                resolved = get_vit_attn_backend(head_size=D, dtype=dtype)
                if resolved.name != backend_name:
                    print(f"[UNSUPPORTED] requested={backend_name} resolved={resolved.name} for H={H}, D={D}")
                    continue
                attn = MMEncoderAttention(
                    num_heads=H, head_size=D, scale=D**-0.5, prefix=f"test_h{H}_d{D}"
                ).to(device=device, dtype=dtype).eval()

                for S in [1024, 4096, 16384]:
                    torch.manual_seed(0)
                    cu_seqlens, max_seqlen, seq_lens = build_metadata(resolved, S, H, D, device)
                    x_qkv = torch.randn(S, 1, 3 * H * D, device=device, dtype=dtype)
                    ang = torch.randn(S, D // 2, device=device, dtype=torch.float32)
                    cos, sin = torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)

                    # 3 alternating rounds for combined to reduce noise
                    b_rope, (qb, kb, vb) = bench_cg(lambda: arm_b_rope(x_qkv, cos, sin, H, apply_rot))
                    c_rope, (qc, kc, vc) = bench_cg(lambda: arm_c_rope(x_qkv, cos, sin, H, apply_rot))

                    b_attn, out_b = bench_cg(lambda: attn(query=qb, key=kb, value=vb, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=seq_lens))
                    c_attn, out_c = bench_cg(lambda: attn(query=qc, key=kc, value=vc, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=seq_lens))

                    def comb_b():
                        q_, k_, v_ = arm_b_rope(x_qkv, cos, sin, H, apply_rot)
                        return attn(query=q_, key=k_, value=v_, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=seq_lens)

                    def comb_c():
                        q_, k_, v_ = arm_c_rope(x_qkv, cos, sin, H, apply_rot)
                        return attn(query=q_, key=k_, value=v_, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=seq_lens)

                    cb_runs, cc_runs = [], []
                    for r in range(3):
                        if r % 2 == 0:
                            tb, ob = bench_cg(comb_b, warmup=6, iters=30)
                            tc, oc = bench_cg(comb_c, warmup=6, iters=30)
                        else:
                            tc, oc = bench_cg(comb_c, warmup=6, iters=30)
                            tb, ob = bench_cg(comb_b, warmup=6, iters=30)
                        cb_runs.append(tb)
                        cc_runs.append(tc)

                    b_comb = statistics.median(cb_runs)
                    c_comb = statistics.median(cc_runs)
                    cos_sim = F.cosine_similarity(ob.float().flatten(), oc.float().flatten(), dim=0).item()
                    max_diff = (ob - oc).abs().max().item()
                    assert cos_sim > 0.9999, f"Correctness mismatch: cos={cos_sim}, max_diff={max_diff}"

                    delta = (c_comb - b_comb) / b_comb * 100.0
                    rows.append((resolved.name, H, D, S, b_rope, c_rope, b_attn, c_attn, b_comb, c_comb, delta, cos_sim, max_diff))

                    # Dump full profiler kernel names once per backend at (H=2, D=72, S=16384)
                    if not kernel_dump_done and H == 2 and D == 72 and S == 16384:
                        kernel_dump_done = True
                        print(f"\n=== FULL PROFILED KERNELS ({resolved.name}, H={H}, D={D}, S={S}) ===")
                        for lbl, fn in [("Arm B (#51537)", comb_b), ("Arm C (#46)", comb_c)]:
                            fn(); torch.cuda.synchronize()
                            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                                fn(); torch.cuda.synchronize()
                            print(f"  [{lbl}]")
                            for e in sorted([x for x in prof.key_averages() if x.self_device_time_total > 0], key=lambda x: -x.self_device_time_total):
                                print(f"    {e.self_device_time_total:7.1f} us | calls={e.count:2d} | {e.key}")
    return rows


def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__} | CUDA: {torch.version.cuda}")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29527")
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, "env://", 0)
        initialize_model_parallel(tensor_model_parallel_size=1)

    all_rows = []
    for bname in ["FLASH_ATTN", "FLASHINFER"]:
        all_rows.extend(run_backend(bname, device, dtype))

    print("\n| Backend | H | D | S | B RoPE us | C RoPE us | B Attention us | C Attention us | B Combined us | C Combined us | B->C Delta |")
    print("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in all_rows:
        bn, H, D, S, br, cr, ba, ca, bc, cc, delta, cs, md = r
        print(f"| {bn} | {H} | {D} | {S} | {br:.1f} | {cr:.1f} | {ba:.1f} | {ca:.1f} | {bc:.1f} | {cc:.1f} | {delta:+.2f}% |")


if __name__ == "__main__":
    main()
