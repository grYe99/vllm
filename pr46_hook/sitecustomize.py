import os
if os.environ.get("VLLM_PR46_FUSED_ROPE") == "1":
    import importlib
    _orig_import = __import__
    # Patch lazily via import hook or right after qwen2_5_vl is loaded
    import sys
    from importlib.abc import MetaPathFinder

    class _PR46Patcher(MetaPathFinder):
        _done = False
        def find_spec(self, fullname, path, target=None):
            return None

    # Simpler: monkeypatch on vllm.model_executor.models.qwen2_5_vl import via sys.meta_path wrapper
    class _PostImportHook:
        def __init__(self):
            self._patching = False
        def find_spec(self, fullname, path, target=None):
            if fullname == "vllm.model_executor.models.qwen2_5_vl" and not self._patching:
                self._patching = True
                try:
                    for finder in sys.meta_path:
                        if finder is self:
                            continue
                        spec = finder.find_spec(fullname, path, target)
                        if spec is not None and spec.loader is not None:
                            orig_exec = spec.loader.exec_module
                            def _wrapped_exec(module, _orig=orig_exec):
                                _orig(module)
                                _patch_module(module)
                            spec.loader.exec_module = _wrapped_exec
                            return spec
                finally:
                    self._patching = False
            return None

    def _patch_module(mod):
        import einops
        from vllm.kernels.triton.fused_vit_rope import fused_vit_neox_rope
        cls = mod.Qwen2_5_VisionAttention
        def _fwd(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
            x, _ = self.qkv(x)
            seq_len, batch_size, _ = x.shape
            qkv = einops.rearrange(
                x, "s b (three head head_dim) -> b s three head head_dim",
                three=3, head=self.num_attention_heads_per_partition,
            )
            if rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
                q, k = fused_vit_neox_rope(qkv[:, :, 0], qkv[:, :, 1], rotary_pos_emb_cos, rotary_pos_emb_sin)
                v = qkv[:, :, 2]
            else:
                q, k, v = qkv.unbind(dim=2)
            ctx = self.attn(query=q, key=k, value=v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, sequence_lengths=sequence_lengths)
            ctx = einops.rearrange(ctx, "b s h d -> s b (h d)", b=batch_size).contiguous()
            out, _ = self.proj(ctx)
            return out
        cls.forward = _fwd
        print("[PR46] Patched Qwen2_5_VisionAttention.forward with fused_vit_neox_rope", flush=True)

    sys.meta_path.insert(0, _PostImportHook())
