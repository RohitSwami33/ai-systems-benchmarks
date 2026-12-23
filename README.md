# AI Systems Benchmarks

Reproducible local inference, quantization, desktop grounding, and ARM64 kernel benchmarks measured on constrained hardware (**16 GB Apple M4** and **NVIDIA T4/L4**), including honest negative findings.

## Benchmark Suite

| Directory | System / Experiment | Key Result |
|---|---|---|
| [`cua-grounding/`](./cua-grounding/) | Local computer-use grounding (`cua-driver` Rust MCP + `UI-TARS-2B-MLX-4bit`, 300+ dry-run runs) | **7.68 s → 2.33 s** median latency (−70%), **16/16 byte-identical coordinates**, ~950–970 MB RSS |
| [`arm64-neon-microkernel/`](./arm64-neon-microkernel/) | Single-thread ARM64 NEON `q4_0×q8_0` SDOT microkernel race, fused Gated DeltaNet kernel, & KleidiAI repack | **3.96 → 90.0 GFLOP/s** (vs. 92.8 ceiling); **143.8 → 70.2 µs** GDN step (30/30 tests); **8,023 → 2,692 MiB** model |
| [`strata-metal-moe/`](./strata-metal-moe/) | Strata Metal SSD expert streaming for 2-bit 72B MoE + `q6k_edit.c` quantized weight editing | **4.45–4.9 tok/s** warm (vs. 0.55–1.11 CPU `llama.cpp`), **18/18 kernel parity tests**; **3/12 → 0/12** refusals across 42 tensors |

## Honest Negative Findings

Publishing what *did not* beat the baseline is just as important as publishing wins:

- **Speculative decoding with Tencent DSpine on M4 16 GB:** On 4-bit `Qwen3-8B`, DSpine measured **17.8 tok/s** (`T=0`, 5.74 accept/round) and **14.9 tok/s** (`T=1`, 3.49 accept/round) — slower than plain autoregressive decoding at **21.4 tok/s** (8.6 GB peak). On Apple M4, 4-bit target decode is cheap enough that speculative verification overhead is not amortized.
- **Splash `1.6.0` memory-cap override:** Patching `SPLASH_WORKING_SET_MARGIN_BYTES=0` bypassed Splash's planning margin, confirming that macOS's own host free-memory gate still blocks a 12 GB resident model on 16 GB unified memory.
- **Sub-832px vision grounding:** Resolutions `≤768px` cut latency under 2.7 s but lost small-target recall (e.g., `SUBMIT` error `9 → 466 px` at `768px`). `max_tokens=12` truncated `24/24` coordinate outputs and was rejected.
- **ARM64 microkernel rejections:** Nibble-trick (`78.3 GFLOP/s`) and `i8mm` dual-row (`65.2 GFLOP/s`) were empirically slower than the 4-block `vdotq_s32` SDOT kernel (`90.0 GFLOP/s`) on Apple M4.

## Related Code & Papers

- **LLM Post-Training & Qwen3.5-4B Preprint:** [`RohitSwami33/LLM`](https://github.com/RohitSwami33/LLM) · [`doi:10.5281/zenodo.25468248`](https://doi.org/10.5281/zenodo.25468248)
- **Upstream `llama.cpp` ARM64 Contribution:** [`ggml-org/llama.cpp#34425`](https://github.com/ggml-org/llama.cpp/pull/34425)
- **Chameleon Adaptive Honeypot:** [`RohitSwami33/Chameleon-cybersecurity-ml`](https://github.com/RohitSwami33/Chameleon-cybersecurity-ml) · [`arXiv:2608.15407`](https://arxiv.org/abs/2608.15407)
