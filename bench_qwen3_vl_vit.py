#!/usr/bin/env python3
"""Reproducible 27-layer Qwen3-VL ViT benchmark (explicit pre-PR baseline vs fused_vit_neox_rope).

Measures CUDA Graph + Cold-L2 (256 MB flush) latency and CosSim across 1K, 4K, 16K tokens.
Both the pre-PR baseline forward (einops.rearrange + contiguous + ApplyRotaryEmb) and
the PR fused forward (fused_vit_neox_rope) are explicitly defined so running this script
on a PR-head checkout never accidentally compares Fused vs Fused.
"""
import argparse
import glob
import os

import einops
import torch
import torch.nn.functional as F
from safetensors.torch import safe_open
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
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer


def bench_cg(fn, warmup=5, iters=25):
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
    return ts[len(ts) // 2], out


def make_baseline_attn_fwd(m):
    """Explicit pre-PR Qwen2_5_VisionAttention.forward (rearrange + contiguous + ApplyRotaryEmb)."""
    def fwd(x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
        x, _ = m.qkv(x)
        seq_len, batch_size, _ = x.shape
        qkv = einops.rearrange(
            x,
            "s b (three head head_dim) -> b s three head head_dim",
            three=3,
            head=m.num_attention_heads_per_partition,
        )
        if rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            qk, v = qkv[:, :, :2], qkv[:, :, 2]
            qk_reshaped = einops.rearrange(
                qk, "b s two head head_dim -> (two b) s head head_dim", two=2
            ).contiguous()
            qk_rotated = m.apply_rotary_emb(
                qk_reshaped, rotary_pos_emb_cos, rotary_pos_emb_sin
            ).view(
                2,
                batch_size,
                seq_len,
                m.num_attention_heads_per_partition,
                m.hidden_size_per_attention_head,
            )
            q, k = qk_rotated.unbind(dim=0)
        else:
            q, k, v = qkv.unbind(dim=2)
        ctx = m.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        ctx = einops.rearrange(ctx, "b s h d -> s b (h d)", b=batch_size).contiguous()
        out, _ = m.proj(ctx)
        return out

    return fwd


def make_fused_attn_fwd(m):
    """PR #46 Qwen2_5_VisionAttention.forward using fused_vit_neox_rope."""
    def fwd(x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
        x, _ = m.qkv(x)
        seq_len, batch_size, _ = x.shape
        qkv = einops.rearrange(
            x,
            "s b (three head head_dim) -> b s three head head_dim",
            three=3,
            head=m.num_attention_heads_per_partition,
        )
        if rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            q, k = fused_vit_neox_rope(
                qkv[:, :, 0], qkv[:, :, 1], rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            v = qkv[:, :, 2]
        else:
            q, k, v = qkv.unbind(dim=2)
        ctx = m.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        ctx = einops.rearrange(ctx, "b s h d -> s b (h d)", b=batch_size).contiguous()
        out, _ = m.proj(ctx)
        return out

    return fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/qwen3-vl-8b")
    args = ap.parse_args()

    device, dtype = torch.device("cuda:0"), torch.bfloat16
    torch.set_default_dtype(dtype)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29521")

    hf_cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)

    class _ModelCfgStub:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def __getattr__(self, n):
            return False if n.startswith(("is_", "use_", "disable_")) else None

    vllm_cfg = VllmConfig(load_config=LoadConfig(), compilation_config=CompilationConfig())
    vllm_cfg.model_config = _ModelCfgStub(
        multimodal_config=MultiModalConfig(),
        dtype=dtype,
        hf_config=hf_cfg,
        hf_text_config=hf_cfg.text_config,
        enforce_eager=False,
    )

    with set_current_vllm_config(vllm_cfg), torch.no_grad():
        init_distributed_environment(1, 0, "env://", 0)
        initialize_model_parallel(tensor_model_parallel_size=1)

        vit = Qwen3_VisionTransformer(
            vision_config=hf_cfg.vision_config,
            norm_eps=1e-6,
            quant_config=None,
            prefix="visual",
        ).to(device=device, dtype=dtype).eval()

        ws = []
        for sf in sorted(glob.glob(os.path.join(args.model, "*.safetensors"))):
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        ws.append((k[len("model.visual."):], f.get_tensor(k)))
                    elif k.startswith("visual."):
                        ws.append((k[len("visual."):], f.get_tensor(k)))
        if not ws:
            raise RuntimeError(f"No visual weights found in safetensors under {args.model}")
        loaded = vit.load_weights(ws)
        expected = set(dict(vit.named_parameters()).keys())
        missing = expected - loaded
        if missing:
            raise RuntimeError(
                f"Failed to load {len(missing)} visual parameters (sample: {sorted(missing)[:5]})"
            )
        print(f"Loaded {len(loaded)}/{len(expected)} real visual parameters from {args.model}")

        baseline_fwds = [make_baseline_attn_fwd(b.attn) for b in vit.blocks]
        fused_fwds = [make_fused_attn_fwd(b.attn) for b in vit.blocks]

        def toggle(fused: bool):
            for blk, bf, ff in zip(vit.blocks, baseline_fwds, fused_fwds):
                blk.attn.forward = ff if fused else bf

        pdim = vit.patch_embed.proj.in_channels * vit.temporal_patch_size * vit.patch_size * vit.patch_size
        for lbl, grid in [("1K", [[1, 32, 32]]), ("4K", [[1, 64, 64]]), ("16K", [[1, 64, 64]] * 4)]:
            tot = sum(t * h * w for t, h, w in grid)
            x = torch.randn(tot, pdim, device=device, dtype=dtype)
            meta = vit.prepare_encoder_metadata(grid)
            toggle(False)
            tb, ob = bench_cg(lambda: vit(x, grid, encoder_metadata=meta))
            ob = ob.clone()
            toggle(True)
            to, oo = bench_cg(lambda: vit(x, grid, encoder_metadata=meta))
            cs = F.cosine_similarity(ob.float().flatten(), oo.float().flatten(), dim=0).item()
            print(f"VIT {lbl:3s}: base={tb:.3f}ms opt={to:.3f}ms speedup={tb/to:.3f}x ({(tb-to)/tb*100:+.1f}%) cos={cs:.6f}")


if __name__ == "__main__":
    main()
