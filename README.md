# Reproducibility & Benchmark Archive — `fused_vit_neox_rope` (PR #46)

Standalone benchmark scripts and archived H800 NVL results for `grYe99/vllm#46` (`[Perf][Multimodal] Fuse Qwen-VL ViT RoPE and preserve contiguous Q/K outputs for FlashInfer`), comparing:

- **Arm A (Original `main`)**: `einops.rearrange(...).contiguous()` + `ApplyRotaryEmb`
- **Arm B (Upstream `#51537`)**: packed zero-copy view `qkv[:, :, :2].flatten(2, 3)` → `ApplyRotaryEmb` → `.unflatten(2, (2, -1)).unbind(dim=2)`
- **Arm C (PR `#46`)**: `fused_vit_neox_rope(qkv[:, :, 0], qkv[:, :, 1], cos, sin)`

## Environment

- **GPU:** NVIDIA H800 NVL 96GB (SM90, dedicated idle GPU 7)
- **Software:** PyTorch `2.14.0+cu130`, Triton `3.8.0`, CUDA `13.0`, vLLM `0.34.0` container with PR `#46` kernel/attention/warmup files overlaid
- **Model:** `Qwen/Qwen3-VL-8B-Instruct` (real vision weights, 27 layers, `H=16, D=72`, BF16)
- **Attention Backends:** `FLASH_ATTN` (FlashAttention-3 SM90) and `FLASHINFER` (cuDNN SM90)
- **Timing Methodology:** CUDA Graph replay + 256 MiB Cold-L2 flush per iteration, median over iterations, 3 alternating rounds for E2E ViT & Online Serving

## Scripts

| Script | Purpose |
| :--- | :--- |
| `bench_3arm_abc.py` | Layout/memory audit, 40-shape 3-arm microbenchmark, single-layer RoPE+Attention breakdown with profiler copy-kernel verification, and 27L Pure ViT E2E (`FLASH_ATTN` + `FLASHINFER`) |
| `bench_small_head_combined.py` | Small local-head (`H ∈ {2, 4}`, `D ∈ {72, 80}`, `S ∈ {1024, 4096, 16384}`) combined `RoPE + Attention` latency for Arm B vs Arm C on `FLASH_ATTN` and `FLASHINFER`, plus full `torch.profiler` kernel dump |
| `bench_local_heads.py` | Two-arm (`A` vs `C`) 40-shape local-heads microbenchmark |
| `bench_qwen3_vl_vit.py` | Two-arm (`A` vs `C`) 27L Pure ViT benchmark |
| `run_serve_ab.sh` + `pr46_hook/sitecustomize.py` | 3-round alternating Online Serving A/B harness |
| `eval_mmstar.py` | Full 1,500-question MMStar accuracy & agreement evaluator (`temperature=0`) |

### Commands

```bash
# 1. Three-arm microbenchmark, single-layer breakdown, and 27L Pure ViT E2E
CUDA_VISIBLE_DEVICES=7 python3 bench_3arm_abc.py

# 2. Small local-head (H=2, 4) combined RoPE + Attention latency & profiler dump
CUDA_VISIBLE_DEVICES=7 python3 bench_small_head_combined.py

# 3. Online Serving A/B (requires distinct base/head binaries or USE_OVERLAY_HOOK=1)
USE_OVERLAY_HOOK=1 CUDA_VISIBLE_DEVICES=7 bash run_serve_ab.sh

# 4. MMStar evaluation against running server
python3 eval_mmstar.py --port 8000 --out mmstar_results.json
```

---

## Archived Results (NVIDIA H800 NVL, BF16)

### 1. Exact Profiled Copy Kernels (`torch.profiler`, `FLASHINFER`, `H=2, D=72, S=16384`)

- **Arm B (`#51537`)**:
  - `155.7 us | calls=1 | cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x128_4x1x1_cga1x1x1_kernel0_0`
  - `13.2 us | calls=2 | void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#12}::operator()() const::{lambda(c10::BFloat16)#1}>...>` *(the 2 `q.contiguous()` / `k.contiguous()` materializations in `vit_flashinfer_wrapper`)*
  - `11.1 us | calls=1 | rotary_kernel`
  - `3.1 us | calls=1 | cudnn::fusion::qkv_tma_setup(...)`
  - `0.9 us | calls=1 | Memset (Device)`
- **Arm C (`PR #46`)**:
  - `153.8 us | calls=1 | cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x128_4x1x1_cga1x1x1_kernel0_0`
  - `16.2 us | calls=1 | _fused_vit_neox_rope_kernel`
  - `2.8 us | calls=1 | cudnn::fusion::qkv_tma_setup(...)`
  - `0.9 us | calls=1 | Memset (Device)`
  - **0 `direct_copy_kernel_cuda` calls.**

At `H=16, D=72` (`Qwen3-VL-8B` full heads), the same 2 `direct_copy_kernel_cuda` calls in FlashInfer Arm B take **25.5 us** (`S=4096`) and **119.0 us** (`S=16384`) per layer (vs **0.0 us** for Arm C).

### 2. Pure 27-Layer `Qwen3-VL-8B-Instruct` ViT E2E (3 Alternating Rounds, `H=16, D=72`)

| Backend | Tokens | Arm A (ms) | Arm B #51537 (ms) | Arm C #46 (ms) | A → B | A → C | B → C | CosSim B-A | CosSim C-A |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN` (FA3) | 1K (`1×32×32`) | 4.760 | 4.607 | 4.525 | +3.22% | +4.93% | +1.77% | 1.000000 | 1.000000 |
| `FLASH_ATTN` (FA3) | 4K (`1×64×64`) | 19.344 | 18.675 | 18.411 | +3.46% | +4.82% | +1.41% | 1.000000 | 1.000000 |
| `FLASH_ATTN` (FA3) | 16K (`4×64×64`) | 76.479 | 73.894 | 72.515 | +3.38% | +5.18% | +1.87% | 1.000000 | 1.000000 |
| `FLASHINFER` (cuDNN) | 1K (`1×32×32`) | 4.309 | 4.405 | 4.093 | -2.23% | +5.02% | +7.09% | 1.000000 | 1.000000 |
| `FLASHINFER` (cuDNN) | 4K (`1×64×64`) | 21.089 | 21.115 | 20.146 | -0.12% | +4.47% | +4.59% | 1.000000 | 1.000000 |
| `FLASHINFER` (cuDNN) | 16K (`4×64×64`) | 83.399 | 83.124 | 79.541 | +0.33% | +4.63% | +4.31% | 1.000000 | 1.000000 |

### 3. Small Local-Head Combined `RoPE + Attention` Latency (Arm B vs Arm C, Simulated Local Attention)

`Delta = (C_combined - B_combined) / B_combined * 100%` (negative = Arm C faster).

| Backend | H | D | S | B RoPE us | C RoPE us | B Attn us | C Attn us | B Combined us | C Combined us | B→C Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN` | 2 | 72 | 1024 | 6.0 | 6.8 | 24.3 | 24.3 | 27.3 | 28.2 | +3.16% |
| `FLASH_ATTN` | 2 | 72 | 4096 | 9.0 | 9.6 | 48.6 | 48.9 | 53.9 | 54.9 | +1.90% |
| `FLASH_ATTN` | 2 | 72 | 16384 | 17.9 | 20.1 | 162.2 | 162.2 | 173.8 | 176.4 | +1.53% |
| `FLASH_ATTN` | 2 | 80 | 1024 | 6.7 | 7.2 | 24.8 | 24.9 | 27.8 | 28.4 | +2.18% |
| `FLASH_ATTN` | 2 | 80 | 4096 | 8.3 | 9.6 | 47.4 | 47.6 | 52.1 | 53.7 | +3.07% |
| `FLASH_ATTN` | 2 | 80 | 16384 | 15.3 | 20.4 | 160.3 | 160.3 | 169.3 | 174.9 | +3.35% |
| `FLASH_ATTN` | 4 | 72 | 1024 | 7.4 | 7.5 | 26.8 | 27.4 | 30.9 | 31.1 | +0.62% |
| `FLASH_ATTN` | 4 | 72 | 4096 | 11.4 | 10.7 | 102.9 | 103.3 | 110.4 | 109.6 | -0.72% |
| `FLASH_ATTN` | 4 | 72 | 16384 | 29.0 | 24.4 | 248.9 | 254.0 | 277.5 | 275.6 | -0.71% |
| `FLASH_ATTN` | 4 | 80 | 1024 | 7.3 | 7.9 | 28.2 | 27.7 | 30.5 | 30.8 | +1.15% |
| `FLASH_ATTN` | 4 | 80 | 4096 | 10.4 | 10.8 | 103.4 | 103.1 | 108.5 | 109.0 | +0.44% |
| `FLASH_ATTN` | 4 | 80 | 16384 | 23.2 | 24.5 | 245.2 | 245.2 | 268.7 | 271.1 | +0.89% |
| `FLASHINFER` | 2 | 72 | 1024 | 6.7 | 7.3 | 43.9 | 35.5 | 45.3 | 39.4 | -13.06% |
| `FLASHINFER` | 2 | 72 | 4096 | 8.9 | 9.5 | 94.8 | 85.5 | 98.8 | 92.5 | -6.32% |
| `FLASHINFER` | 2 | 72 | 16384 | 17.6 | 19.9 | 179.8 | 163.1 | 187.9 | 177.6 | -5.47% |
| `FLASHINFER` | 2 | 80 | 1024 | 6.6 | 7.2 | 44.3 | 35.3 | 45.2 | 39.2 | -13.25% |
| `FLASHINFER` | 2 | 80 | 4096 | 8.4 | 9.8 | 95.6 | 85.4 | 97.6 | 92.1 | -5.67% |
| `FLASHINFER` | 2 | 80 | 16384 | 15.1 | 20.3 | 177.8 | 159.7 | 184.0 | 175.4 | -4.68% |
| `FLASHINFER` | 4 | 72 | 1024 | 7.2 | 7.5 | 44.5 | 35.7 | 46.1 | 39.6 | -14.17% |
| `FLASHINFER` | 4 | 72 | 4096 | 11.7 | 11.1 | 107.7 | 94.7 | 111.9 | 101.2 | -9.61% |
| `FLASHINFER` | 4 | 72 | 16384 | 28.7 | 24.2 | 323.4 | 295.8 | 348.1 | 319.8 | -8.12% |
| `FLASHINFER` | 4 | 80 | 1024 | 6.8 | 7.4 | 43.9 | 35.4 | 45.7 | 39.6 | -13.24% |
| `FLASHINFER` | 4 | 80 | 4096 | 10.4 | 10.9 | 106.6 | 93.8 | 110.4 | 100.4 | -9.10% |
| `FLASHINFER` | 4 | 80 | 16384 | 23.3 | 24.5 | 321.6 | 291.3 | 334.8 | 310.0 | -7.43% |

### 4. Complete 40-Shape Isolated RoPE Microbenchmark (A vs B vs C, BF16, B=1)

| H | D | S | A us | B us | C us | A/B | A/C | B/C | Max Diff B-A | Max Diff C-A |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 72 | 256 | 9.4 | 6.0 | 6.6 | 1.56x | 1.43x | 0.92x | 0.00000 | 0.00000 |
| 1 | 72 | 1024 | 10.5 | 6.4 | 7.0 | 1.65x | 1.51x | 0.91x | 0.00000 | 0.00000 |
| 1 | 72 | 4096 | 11.7 | 7.7 | 9.2 | 1.52x | 1.28x | 0.84x | 0.00000 | 0.00000 |
| 1 | 72 | 16384 | 20.3 | 12.1 | 18.4 | 1.68x | 1.11x | 0.66x | 0.00000 | 0.00000 |
| 1 | 80 | 256 | 10.3 | 6.1 | 6.6 | 1.69x | 1.55x | 0.92x | 0.00000 | 0.00000 |
| 1 | 80 | 1024 | 10.4 | 6.2 | 6.8 | 1.68x | 1.53x | 0.91x | 0.00000 | 0.00000 |
| 1 | 80 | 4096 | 11.3 | 7.7 | 9.3 | 1.47x | 1.22x | 0.83x | 0.00000 | 0.00000 |
| 1 | 80 | 16384 | 19.2 | 11.4 | 18.4 | 1.69x | 1.04x | 0.62x | 0.00000 | 0.00000 |
| 2 | 72 | 256 | 10.0 | 5.9 | 6.4 | 1.71x | 1.56x | 0.91x | 0.00000 | 0.00000 |
| 2 | 72 | 1024 | 10.8 | 6.3 | 7.2 | 1.70x | 1.49x | 0.88x | 0.00000 | 0.00000 |
| 2 | 72 | 4096 | 14.7 | 9.3 | 10.0 | 1.58x | 1.46x | 0.93x | 0.00000 | 0.00000 |
| 2 | 72 | 16384 | 31.0 | 17.9 | 20.2 | 1.73x | 1.53x | 0.89x | 0.00000 | 0.00000 |
| 2 | 80 | 256 | 10.5 | 6.2 | 6.8 | 1.70x | 1.55x | 0.91x | 0.00000 | 0.00000 |
| 2 | 80 | 1024 | 10.8 | 6.7 | 7.3 | 1.63x | 1.49x | 0.92x | 0.00000 | 0.00000 |
| 2 | 80 | 4096 | 14.1 | 8.9 | 9.9 | 1.59x | 1.43x | 0.90x | 0.00000 | 0.00000 |
| 2 | 80 | 16384 | 29.2 | 15.3 | 20.4 | 1.90x | 1.43x | 0.75x | 0.00000 | 0.00000 |
| 4 | 72 | 256 | 10.3 | 6.0 | 6.6 | 1.70x | 1.56x | 0.92x | 0.00000 | 0.00000 |
| 4 | 72 | 1024 | 12.0 | 7.5 | 7.5 | 1.60x | 1.61x | 1.00x | 0.00000 | 0.00000 |
| 4 | 72 | 4096 | 19.6 | 11.5 | 10.7 | 1.71x | 1.84x | 1.08x | 0.00000 | 0.00000 |
| 4 | 72 | 16384 | 53.2 | 29.2 | 24.2 | 1.82x | 2.20x | 1.20x | 0.00000 | 0.00000 |
| 4 | 80 | 256 | 10.1 | 6.0 | 6.6 | 1.70x | 1.54x | 0.91x | 0.00000 | 0.00000 |
| 4 | 80 | 1024 | 11.1 | 7.1 | 7.8 | 1.56x | 1.43x | 0.91x | 0.00000 | 0.00000 |
| 4 | 80 | 4096 | 19.1 | 10.3 | 10.9 | 1.85x | 1.74x | 0.94x | 0.00000 | 0.00000 |
| 4 | 80 | 16384 | 50.8 | 23.5 | 24.7 | 2.17x | 2.06x | 0.95x | 0.00000 | 0.00000 |
| 8 | 72 | 256 | 10.6 | 6.4 | 7.1 | 1.67x | 1.50x | 0.90x | 0.00000 | 0.00000 |
| 8 | 72 | 1024 | 14.7 | 9.1 | 8.4 | 1.61x | 1.76x | 1.09x | 0.00000 | 0.00000 |
| 8 | 72 | 4096 | 30.0 | 16.8 | 14.4 | 1.79x | 2.08x | 1.17x | 0.00000 | 0.00000 |
| 8 | 72 | 16384 | 100.5 | 50.0 | 37.9 | 2.01x | 2.66x | 1.32x | 0.00000 | 0.00000 |
| 8 | 80 | 256 | 10.3 | 6.2 | 7.0 | 1.67x | 1.47x | 0.88x | 0.00000 | 0.00000 |
| 8 | 80 | 1024 | 14.1 | 8.2 | 8.2 | 1.73x | 1.73x | 1.00x | 0.00000 | 0.00000 |
| 8 | 80 | 4096 | 28.8 | 14.5 | 14.0 | 1.98x | 2.06x | 1.04x | 0.00000 | 0.00000 |
| 8 | 80 | 16384 | 94.6 | 38.2 | 35.2 | 2.48x | 2.69x | 1.09x | 0.00000 | 0.00000 |
| 16 | 72 | 256 | 11.5 | 7.4 | 8.4 | 1.55x | 1.37x | 0.88x | 0.00000 | 0.00000 |
| 16 | 72 | 1024 | 19.6 | 11.3 | 10.5 | 1.73x | 1.87x | 1.08x | 0.00000 | 0.00000 |
| 16 | 72 | 4096 | 52.6 | 27.9 | 22.4 | 1.89x | 2.35x | 1.25x | 0.00000 | 0.00000 |
| 16 | 72 | 16384 | 193.3 | 93.9 | 64.6 | 2.06x | 2.99x | 1.45x | 0.00000 | 0.00000 |
| 16 | 80 | 256 | 11.2 | 7.3 | 8.9 | 1.52x | 1.26x | 0.83x | 0.00000 | 0.00000 |
| 16 | 80 | 1024 | 18.9 | 10.1 | 10.6 | 1.87x | 1.79x | 0.96x | 0.00000 | 0.00000 |
| 16 | 80 | 4096 | 49.7 | 22.0 | 20.7 | 2.26x | 2.40x | 1.06x | 0.00000 | 0.00000 |
| 16 | 80 | 16384 | 180.2 | 69.0 | 58.7 | 2.61x | 3.07x | 1.18x | 0.00000 | 0.00000 |
