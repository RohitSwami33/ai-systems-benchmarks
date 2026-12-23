# Strata Metal 72B MoE Serving, `q6k_edit.c` & Honest Negative Findings

Benchmarks and engine patches for serving 2-bit 72B hybrid MoE models on a **16 GB Apple M4** via SSD expert streaming, plus standalone quantized GGUF weight editing and speculative decoding evaluations.

## 1. Strata Metal vs. `llama.cpp` (2-bit 72B MoE, 16 GB M4)

Target model: `Unsloth UD-IQ2_XS` (43.81 GiB native Metal repack + 39.38 GiB `.experts` sidecar, `STRATA_METAL_STREAM=1`, 60k `q4_0` KV context).

| Engine / Configuration | Decode Throughput | Notes |
|---|---:|---|
| `llama.cpp` (custom HC-stream mean patch) | 0.55–1.11 tok/s | CPU-only (`-ngl 0`); `-ngl 99` hit `SIGBUS`, `-ngl 20` OOM |
| Strata plain (no draft) | 3.46–4.06 tok/s | SSD expert streaming |
| Strata + stock DFlash2 pack | 4.21 tok/s | 4–8× faster than CPU `llama.cpp` |
| **Strata + tuned `strata1.q4_0-selq4` DFlash2** | **4.45–4.9 tok/s warm** | **Peaks 5.5–6.2 tok/s on prose; 76–82% draft acceptance** (340 MB draft, conf `0.7`) |

Additional variant tested: `ISTA-DASLab Qwen3.8-Flash-Next-GSQ-RCO-Coder` (`IQ1_M`, 58.4 GB across 2 shards; `dense.bin` 1.4 GB + `experts.bin` 23.42 GiB) served at **2.2 tok/s cold → 3.5 tok/s warm** (82-expert cache prefilled, 3.6 GB VRAM free).

### Engine Patches & Verification (`49 insertions, 6 deletions`)
1. `metal/src/engine/window.cpp`: Fixed silent corruption where BF16 `blk.1.ple_conv1d.weight` was misread as F16 `half` (narrowed `BF16 → F32 → F16` alongside existing `F32 → F16`).
2. `metal/src/mtl_rt.mm`: Added macOS 15 CLT compatibility shims for `MTLGPUFamilyMetal4` / MSL 4.1 KVC compile crashes on pre-macOS 26 SDKs.
3. `metal/setup_mac.py`, `serve/server.py`, `src/program/generate.cpp`, `strata_control/drafting.py`: Family-aware shards, per-model revisions, sampling override fix, generation loop fix, and DFlash2 defaults.
4. **Verification:** **18/18 Strata Metal kernel parity tests passing** (`gemv`, `mma`, `dense_mm`, `expert`, `moe_mm`, `gr`, `gr2`, `gdn`, `gdn_prompt`, `qsa`, `qsa_prompt`, `pair`, `fuse`, `dsu`, `route`, `sample`, `sample_chain`, `prompt`).

## 2. Standalone Quantized Weight Editing (`q6k_edit.c`)

Because Strata's Metal backend lacked runtime `cvec_upload`, I built a standalone C tool linked directly against `libggml-base.a` to bake directional orthogonalization ($W' = W - \lambda \hat{v}\hat{v}^T W$) in-place into APFS-cloned GGUF shards at exact tensor data offsets:

- **Edit set (layers 4–44, 42 tensors total):** 10 × `blk.N.attn_output` (`Q6_K`, λ=1) + 31 × `blk.N.ssm_out` (`Q8_0`, λ=1) + `output.weight` (`Q6_K`, λ=30).
- **Verification:** Stored-bytes orthogonality check (`orth` / `orth0` modes).
- **12-prompt A/B refusal evaluation (`ab-strata.py`):** **3/12 → 0/12 refusals** while preserving control and math coherence (e.g., `17×24=408`).
- **Diagnostic note:** Isolated `θB θB θB` degenerate-loop collapse via A/B to client sending greedy `temperature: 0` overriding server sampling on 2-bit thinking.

## 3. Honest Negative Findings

### Tencent DSpine Speculative Decoding on M4 16 GB (`Qwen3-8B` 4-bit)

| Mode | Throughput | Acceptance / Round |
|---|---:|---:|
| Plain autoregressive (baseline) | **21.4 tok/s** | — (8.6 GB peak) |
| DSpine (`T=0`) | 17.8 tok/s | 5.74 |
| DSpine (`T=1`) | 14.9 tok/s | 3.49 |

DSpine was empirically **slower** than plain autoregressive decoding on 16 GB Apple M4: 4-bit target decoding is already fast enough that speculative verification overhead is not amortized.

### Splash `1.6.0` Memory-Cap Override (`incoai/splash`)

Patched `runtime/engine/MemoryPlan.hpp` to expose `SPLASH_WORKING_SET_MARGIN_BYTES=0`, bypassing Splash's own planning margin. Confirmed that macOS's host free-memory gate still blocks a 12 GB resident `UD-Q2_K_XL` model on 16 GB unified memory.
