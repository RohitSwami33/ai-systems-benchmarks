# ARM64 NEON Microkernel Race, Gated DeltaNet & KleidiAI Repack

Single-thread ARM64 kernel benchmarks and quantized mobile repack measurements built alongside the Qwen3.5-4B post-training and offline Android inference work ([`RohitSwami33/LLM`](https://github.com/RohitSwami33/LLM) · [`doi:10.5281/zenodo.25468248`](https://doi.org/10.5281/zenodo.25468248)).

**Environment:** Apple M4 (ARM64), Apple Clang 17 (`-O3 -mcpu=native`), single-thread `2560 × 2560` matmul kernel race.

## 1. Hand-Written ARM64 `q4_0 × q8_0` Microkernel Race

| Kernel Variant | Throughput (GFLOP/s) | Notes |
|---|---:|---|
| Scalar baseline | 3.96 | Reference loop |
| NEON FP32 | 34.4 | Vectorized floating-point path |
| Custom `q4_0 × q8_0` SDOT (`vdotq_s32`) | 86.9 | Single-block dot-product kernel |
| **4-block `vdotq_s32` SDOT** | **90.0** | **Best custom kernel (97% of `ggml` ceiling)** |
| Upstream `ggml` ceiling | 92.8 | Reference target |
| *Nibble-trick variant* | *78.3* | *Empirically rejected* |
| *`i8mm` dual-row variant* | *65.2* | *Empirically rejected* |

## 2. Fused Scalar-Gate NEON Gated DeltaNet Kernel

Added `gdn_step_fused_scalar_gate` inside vendored `llama.cpp` (`ggml-cpu/ops.cpp`):

- **Single-thread layer-step latency:** **143.8 µs → 70.2 µs** (**2.05× speedup**)
- **Correctness:** **30/30 `test-backend-ops -o GATED_DELTA_NET`** cases passing
- **Estimated 24-layer GDN decode cost:** **~1,650 µs/token → ~610–720 µs/token**
- **Caveat:** Within the same measurement window, the unchanged `kda=1` path also shifted `70.36 → 42.3 µs` due to layout/environment variance, giving a conservative **1.4–1.7×** within-run ratio.

## 3. KleidiAI `Q4_0`/`Q8_0` Repack & Offline Android KV Cache

Re-quantized Qwen3.5-4B from F16 to a pure `Q4_0` body + `Q8_0` (`attn_v`, `ssm_out`, `output`) mix with zero K-quant residue in **8.3 s**:

| Metric | Before (F16) | After (`Q4_0` / `Q8_0`) |
|---|---:|---:|
| Model size | 8,023.67 MiB | **2,692.42 MiB (−66.4%)** |
| Bits per weight | 16.0 BPW | **5.37 BPW** |
| Tensor mix | F16 | 216 × `q4_0` + 33 × `q8_0` (0 K-quants) |
| KleidiAI buffer | Bypassed on `Q4_K_M` | **`CPU_KLEIDIAI model buffer size = 2688.76 MiB`** |

Wired `GGML_TYPE_Q4_0` K / `GGML_TYPE_Q8_0` V + Walsh-Hadamard `attn_rot` inside JNI `ai_chat.cpp` (`init_context()`). Functional gates verified on ARM64 Android emulator; physical-device on-device `tok/s` A/B remains pending hardware availability.
