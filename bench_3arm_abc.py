#!/usr/bin/env python3
"""3-Arm Comparison on H800 NVL:
  Arm A: Original baseline (rearrange + contiguous + ApplyRotaryEmb)
  Arm B: Upstream #51537 (packed zero-copy QK view: qkv[:, :, :2].flatten(2, 3) -> ApplyRotaryEmb)
  Arm C: Current PR #46 (fused_vit_neox_rope Triton kernel)

Covers:
  1. Layout / stride / storage / kernel launch audit
  2. Task 2.1: 40-shape Microbenchmark (H=[1,2,4,8,16], D=[72,80], S=[256,1024,4096,16384], B=1, BF16)
  3. Task 2.2: Pure 27-layer Qwen3-VL-8B-Instruct ViT E2E (1K, 4K, 16K x 3 alternating rounds, FA3)
  4. Task 3: Downstream Attention Backend Layout Impact (FA3 & FlashInfer/cuDNN if available)
"""
import glob
import os
import statistics

import einops
import torch
import torch.nn.functional as F
import triton
from safetensors.torch import safe_open
from torch.profiler import ProfilerActivity, profile
from transformers import AutoConfig

from vllm.config import (
    CompilationConfig,
    LoadConfig,
    MultiModalConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.kernels.triton.fused_vit_rope import fused_vit_neox_rope
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer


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


def arm_a_rope(x_qkv, cos, sin, H, apply_rot):
    seq_len, batch_size, _ = x_qkv.shape
    qkv = einops.rearrange(
        x_qkv, "s b (three head head_dim) -> b s three head head_dim", three=3, head=H
    )
    qk_r = einops.rearrange(
        qkv[:, :, :2], "b s two head head_dim -> (two b) s head head_dim", two=2
    ).contiguous()
    qk_rot = apply_rot(qk_r, cos, sin).view(2, batch_size, seq_len, H, -1)
    q, k = qk_rot.unbind(dim=0)
    return q, k, qkv[:, :, 2]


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


def audit_layout_and_kernels(device, dtype, apply_rot):
    print("\n================ LAYOUT / STRIDE / STORAGE / KERNELS AUDIT (B=1, S=4096, H=16, D=72) ================")
    B, S, H, D = 1, 4096, 16, 72
    x_qkv = torch.randn(S, B, 3 * H * D, device=device, dtype=dtype)
    ang = torch.randn(S, D // 2, device=device, dtype=torch.float32)
    cos, sin = torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)

    for name, fn in [("Arm A (Baseline)", arm_a_rope), ("Arm B (#51537)", arm_b_rope), ("Arm C (#46)", arm_c_rope)]:
        for _ in range(3):
            fn(x_qkv, cos, sin, H, apply_rot)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            q, k, v = fn(x_qkv, cos, sin, H, apply_rot)
            torch.cuda.synchronize()
        peak_extra = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
        kernels = [e for e in prof.key_averages() if e.self_device_time_total > 0]
        kcount = sum(e.count for e in kernels)
        knames = ", ".join(f"{e.key[:42]}({e.count})" for e in kernels)
        shared = q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
        print(f"  {name:18s}: q.shape={tuple(q.shape)} q.stride={q.stride()} q.contig={q.is_contiguous()} "
              f"k.contig={k.is_contiguous()} q_k_shared_storage={shared} peak_alloc={peak_extra:.1f}MiB "
              f"kernels={kcount} [{knames}]")


def run_task2_1(device, dtype, apply_rot):
    print("\n================ TASK 2.1: 40-SHAPE 3-ARM MICROBENCHMARK (BF16, B=1, CUDA Graph + Cold-L2) ================")
    print("| H | D | S | A us | B us | C us | A/B | A/C | B/C | Max Diff B-A | Max Diff C-A |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    B = 1
    b_over_c_list = []
    for H in [1, 2, 4, 8, 16]:
        for D in [72, 80]:
            for S in [256, 1024, 4096, 16384]:
                torch.manual_seed(0)
                x_qkv = torch.randn(S, B, 3 * H * D, device=device, dtype=dtype)
                ang = torch.randn(S, D // 2, device=device, dtype=torch.float32)
                cos, sin = torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)

                ta, (qa, ka, _) = bench_cg(lambda: arm_a_rope(x_qkv, cos, sin, H, apply_rot))
                tb, (qb, kb, _) = bench_cg(lambda: arm_b_rope(x_qkv, cos, sin, H, apply_rot))
                tc, (qc, kc, _) = bench_cg(lambda: arm_c_rope(x_qkv, cos, sin, H, apply_rot))

                db = max((qb - qa).abs().max().item(), (kb - ka).abs().max().item())
                dc = max((qc - qa).abs().max().item(), (kc - ka).abs().max().item())
                b_over_c_list.append((H, D, S, tb / tc))
                print(f"| {H} | {D} | {S} | {ta:.1f} | {tb:.1f} | {tc:.1f} | {ta/tb:.2f}x | {ta/tc:.2f}x | {tb/tc:.2f}x | {db:.5f} | {dc:.5f} |")
    c_slower_b = [x for x in b_over_c_list if x[3] < 1.0]
    print(f"Summary: B/C < 1.0x count = {len(c_slower_b)}/40 | min B/C = {min(x[3] for x in b_over_c_list):.2f}x | max B/C = {max(x[3] for x in b_over_c_list):.2f}x")


def make_vit_attn_fwd(m, arm: str):
    def fwd(x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
        x_qkv, _ = m.qkv(x)
        seq_len, batch_size, _ = x_qkv.shape
        H = m.num_attention_heads_per_partition
        if rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            if arm == "A":
                q, k, v = arm_a_rope(x_qkv, rotary_pos_emb_cos, rotary_pos_emb_sin, H, m.apply_rotary_emb)
            elif arm == "B":
                q, k, v = arm_b_rope(x_qkv, rotary_pos_emb_cos, rotary_pos_emb_sin, H, m.apply_rotary_emb)
            else:
                q, k, v = arm_c_rope(x_qkv, rotary_pos_emb_cos, rotary_pos_emb_sin, H, m.apply_rotary_emb)
        else:
            qkv = einops.rearrange(x_qkv, "s b (three head head_dim) -> b s three head head_dim", three=3, head=H)
            q, k, v = qkv.unbind(dim=2)
        ctx = m.attn(
            query=q, key=k, value=v,
            cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=sequence_lengths,
        )
        ctx = einops.rearrange(ctx, "b s h d -> s b (h d)", b=batch_size).contiguous()
        out, _ = m.proj(ctx)
        return out
    return fwd


def run_vit_and_backend(model_path, device, dtype, backend_override=None):
    hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    class _Stub:
        def __init__(self, **kw): self.__dict__.update(kw)
        def __getattr__(self, n): return False if n.startswith(("is_", "use_", "disable_")) else None

    mm_cfg = MultiModalConfig(mm_encoder_attn_backend=backend_override)
    vllm_cfg = VllmConfig(load_config=LoadConfig(), compilation_config=CompilationConfig())
    vllm_cfg.model_config = _Stub(
        multimodal_config=mm_cfg, dtype=dtype, hf_config=hf_cfg,
        hf_text_config=hf_cfg.text_config, enforce_eager=False,
    )

    with set_current_vllm_config(vllm_cfg), torch.no_grad():
        vit = Qwen3_VisionTransformer(
            vision_config=hf_cfg.vision_config, norm_eps=1e-6, quant_config=None, prefix="visual"
        ).to(device=device, dtype=dtype).eval()
        print(f"\n================ BACKEND={vit.attn_backend.name} (requested={backend_override}) ================")
        if backend_override is not None:
            assert vit.attn_backend.name == backend_override, (
                f"Expected backend {backend_override}, got {vit.attn_backend.name}"
            )

        ws = []
        for sf in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        ws.append((k[len("model.visual."):], f.get_tensor(k)))
        loaded = vit.load_weights(ws)
        expected = set(dict(vit.named_parameters()).keys())
        assert not (expected - loaded), f"Missing weights: {expected - loaded}"

        # Task 3: Single-layer RoPE vs Attention vs RoPE+Attention breakdown at S=4096 and S=16384
        attn0 = vit.blocks[0].attn
        H = attn0.num_attention_heads_per_partition
        D = attn0.hidden_size_per_attention_head
        print("\n--- Task 3: Single-Layer RoPE + Attention Breakdown (S=4096 & S=16384, CUDA Graph + Cold-L2) ---")
        print("| Backend | S | Arm | RoPE us | Attention us | Combined us | Profiled Copy Kernels (us) |")
        print("|:---|---:|:---|---:|---:|---:|---:|")
        for S, grid in [(4096, [[1, 64, 64]]), (16384, [[1, 64, 64]] * 4)]:
            meta = vit.prepare_encoder_metadata(grid)
            cos, sin = meta["rotary_pos_emb_cos"], meta["rotary_pos_emb_sin"]
            cu_seqlens = meta["cu_seqlens"]
            max_seqlen = meta["max_seqlen"]
            seq_lens = meta.get("sequence_lengths")
            x_qkv = torch.randn(S, 1, 3 * H * D, device=device, dtype=dtype)

            for arm, rfn in [("A", arm_a_rope), ("B", arm_b_rope), ("C", arm_c_rope)]:
                t_rope, (q, k, v) = bench_cg(lambda rfn=rfn: rfn(x_qkv, cos, sin, H, attn0.apply_rotary_emb), warmup=6, iters=30)
                t_attn, _ = bench_cg(lambda q=q, k=k, v=v: attn0.attn(query=q, key=k, value=v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=seq_lens), warmup=6, iters=30)
                def combined(rfn=rfn):
                    q_, k_, v_ = rfn(x_qkv, cos, sin, H, attn0.apply_rotary_emb)
                    return attn0.attn(query=q_, key=k_, value=v_, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=seq_lens)
                t_comb, _ = bench_cg(combined, warmup=6, iters=30)

                # Profile combined once to count copy kernels
                combined()
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    combined()
                    torch.cuda.synchronize()
                copy_evs = [
                    e for e in prof.key_averages()
                    if e.self_device_time_total > 0
                    and any(w in e.key.lower() for w in ["direct_copy", "memcpy", "copy_kernel"])
                    and "rotary" not in e.key.lower()
                    and "flash" not in e.key.lower()
                ]
                copy_cnt = sum(e.count for e in copy_evs)
                copy_us = sum(e.self_device_time_total for e in copy_evs)
                copy_names = "; ".join(f"{e.key} (calls={e.count})" for e in copy_evs)
                print(f"| {vit.attn_backend.name} | {S} | {arm} | {t_rope:.1f} | {t_attn:.1f} | {t_comb:.1f} | {copy_cnt} ({copy_us:.1f} us) |")
                if copy_names:
                    print(f"    -> matched copy kernels: {copy_names}")

        # Task 2.2: Pure 27L ViT E2E x 3 alternating rounds
        print(f"\n--- Task 2.2: Pure 27L Qwen3-VL ViT E2E (3 alternating rounds, CUDA Graph + Cold-L2, {vit.attn_backend.name}) ---")
        print("| Tokens | A ms (med [min,max]) | B ms (med [min,max]) | C ms (med [min,max]) | A->B | A->C | B->C | CosSim B-A | CosSim C-A |")
        print("|:---|:---|:---|:---|---:|---:|---:|---:|---:|")
        pdim = vit.patch_embed.proj.in_channels * vit.temporal_patch_size * vit.patch_size * vit.patch_size
        arm_fwds = {arm: [make_vit_attn_fwd(b.attn, arm) for b in vit.blocks] for arm in ("A", "B", "C")}
        def set_arm(arm):
            for blk, f in zip(vit.blocks, arm_fwds[arm]):
                blk.attn.forward = f

        for lbl, grid in [("1K (1x32x32)", [[1, 32, 32]]), ("4K (1x64x64)", [[1, 64, 64]]), ("16K (4x64x64)", [[1, 64, 64]] * 4)]:
            tot = sum(t * h * w for t, h, w in grid)
            x = torch.randn(tot, pdim, device=device, dtype=dtype)
            meta = vit.prepare_encoder_metadata(grid)
            runs = {"A": [], "B": [], "C": []}
            outs = {}
            orders = [("A", "B", "C"), ("C", "B", "A"), ("B", "C", "A")]
            for order in orders:
                for arm in order:
                    set_arm(arm)
                    t_us, out = bench_cg(lambda: vit(x, grid, encoder_metadata=meta), warmup=5, iters=25)
                    runs[arm].append(t_us / 1000.0)
                    if arm not in outs:
                        outs[arm] = out.clone()
            ma, mb, mc = statistics.median(runs["A"]), statistics.median(runs["B"]), statistics.median(runs["C"])
            cos_ba = F.cosine_similarity(outs["B"].float().flatten(), outs["A"].float().flatten(), dim=0).item()
            cos_ca = F.cosine_similarity(outs["C"].float().flatten(), outs["A"].float().flatten(), dim=0).item()
            ab = (ma - mb) / ma * 100.0
            ac = (ma - mc) / ma * 100.0
            bc = (mb - mc) / mb * 100.0
            fmt = lambda v, arr: f"{v:.3f} [{min(arr):.3f},{max(arr):.3f}]"
            print(f"| {lbl} | {fmt(ma, runs['A'])} | {fmt(mb, runs['B'])} | {fmt(mc, runs['C'])} | {ab:+.2f}% | {ac:+.2f}% | {bc:+.2f}% | {cos_ba:.6f} | {cos_ca:.6f} |")


def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__} | CUDA: {torch.version.cuda}")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29523")

    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        init_distributed_environment(1, 0, "env://", 0)
        initialize_model_parallel(tensor_model_parallel_size=1)
        apply_rot = ApplyRotaryEmb(enforce_enable=True).to(device)
        audit_layout_and_kernels(device, dtype, apply_rot)
        run_task2_1(device, dtype, apply_rot)

    run_vit_and_backend("/qwen3-vl-8b", device, dtype, backend_override="FLASH_ATTN")
    run_vit_and_backend("/qwen3-vl-8b", device, dtype, backend_override="FLASHINFER")


if __name__ == "__main__":
    main()
