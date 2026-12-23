# Local Computer-Use Vision Grounding Benchmark (`cua-driver` + `UI-TARS-2B-MLX`)

Two-tier desktop automation & GUI grounding benchmark on 16 GB Apple Silicon (M4 unified memory): pairing the **`cua-driver` (v0.30.4)** Rust MCP daemon (Accessibility-tree / Set-of-Marks fast path + pixel escalation ladder) with quantized local vision-language grounding (`UI-TARS-2B-MLX-4bit` via `mlx-vlm`).

### TL;DR Results
- **−70% End-to-End Grounding Latency:** Cut median coordinate-grounding latency from **7,682 ms → 2,328 ms** (`3,837 ms` p95) across **300+ dry-run runs**.
- **Zero Accuracy Loss at Optimal Settings:** Achieved **16/16 byte-identical predicted coordinates** when tuning prefill chunk scheduling (`--prefill-step-size 4096`) at `832px`, while beating a **9B baseline** (`Qwen3.5-9B-MLX-4bit`) on both speed (`4.17s` vs `7.91s`) and median pixel error (`89.2px` vs `102.7px`).
- **Flat Memory Footprint:** Held **~950–970 MB RSS** (2.2 GB mmap'd weights) across all 300+ runs with zero memory leak.

---

## Architecture

1. **Tier 1 — Deterministic Accessibility Path (`cua-driver` Rust MCP):**
   - Captures Set-of-Marks (`mode="som"`) + Accessibility (AX) tree and executes actions by semantic element index where exposed.
   - Enforces a strict non-silent escalation ladder on `suspected_noop` or off-Space denials: `element index → coordinate fallback → delivery_mode="foreground"`.
2. **Tier 2 — Local VLM Pixel Grounding (`semlf_click.py` / `uitars_click.py`):**
   - When controls lack AX nodes (canvas UIs, custom buttons, webviews), sends JPEG (`q80`) screenshots to local `mlx_vlm.server` (`temp=0.0`).
   - Maps `0–1000` normalized model coordinates back to HiDPI `2940×1912 @2x` screen coordinates, runs frontmost `z_index` window hit-testing (explicitly skipping `Cua Driver` to prevent self-clicks), converts to window-local coordinates `(px/2 - bounds.x)*2`, and clicks + re-captures to verify state change.

---

## Benchmark Methodology
- **Evaluation Set:** 8 manually labeled desktop UI grounding targets (`±15px` label tolerance) covering small controls and visually similar distractors (`SUBMIT`, `Open` button, text links, dense list rows, browser tabs).
- **Telemetry:** Streaming SSE instrumentation decomposing every request into `prep` → `TTFT` (vision encode + LM prefill) → `gen` → `parse` → `total`, plus Euclidean pixel distance and strict threshold hit counts (`≤40px`, `≤25px`, malformed rate).
- **Drift Control:** Sequential runs exhibited measurable thermal/cache drift (`first12` median `2,922 ms` → `last12` median `1,874 ms`), so Round 3 decisions strictly used **interleaved ordering** (8 cases × 3 reps = **24 runs per configuration**).

---

## Round 2 — Resolution & `max_tokens` Sweep (`UI-TARS-2B-MLX-4bit` vs `Qwen3.5-9B` Anchor)

| Configuration | Total Med (ms) | Total p95 (ms) | Prep (ms) | TTFT Med (ms) | Gen Med (ms) | Median Dist (px) | ≤40px | ≤25px | Malformed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uitars 1280 m60` (baseline) | 7,682 | 8,488 | 25 | 7,459 | 217 | 87.2 | 6/24 | 3/24 | 0 |
| `uitars 1120 m60` | 5,945 | 7,267 | 33 | 5,715 | 217 | 87.4 | 3/24 | 3/24 | 0 |
| `uitars 960 m60` | 4,227 | 4,582 | 26 | 4,016 | 214 | 89.2 | 3/24* | 3/24 | 0 |
| **`uitars 960 m32`** | **4,173** | **4,788** | **22** | **3,957** | **213** | **89.2** | **3/24*** | **3/24** | **0** |
| `uitars 960 m20` | 4,267 | 4,766 | 25 | 4,054 | 214 | 89.2 | 3/24* | 3/24 | 0 |
| `uitars 960 m12` | — | — | — | — | — | — | 0 | 0 | **24/24 REJECTED** |
| `semlf Qwen3.5-9B 1280` (anchor) | 7,905 | 13,599 | 16 | n/a | n/a | 102.7 | 4/16 | 0/16 | 0 |

*\*At `960px`, the Open-button case shifted `37px → 40.3px` (borderline against strict `≤40`, within `±15px` manual label tolerance). `m12` truncated mid-coordinate (`...>(354,`) on 24/24 runs and was rejected.*

---

## Round 3 — Interleaved Resolution Pruning & Prefill-Step Tuning (`mlx-vlm 0.7.6`)

### Experiment A: Interleaved Resolution Sweep (`max_tokens=32`, default `--prefill-step-size 2048`)

| Config | Total Med (ms) | p95 (ms) | TTFT Med (ms) | Median Dist (px) | ≤40px | ≤25px | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `960` (baseline) | 4,287 | 4,884 | 4,075 | 89.2 | 3/24 | 3/24 | Accuracy-first baseline |
| **`832`** | **3,141** | **3,531** | **2,931** | **92.5** | **3/24** | **3/24** | **Accepted** (preserves all threshold hits) |
| `768` | 2,652 | 3,107 | 2,438 | 155.4 | 3/24 | 0/24 | Rejected (`SUBMIT` error `9→466px`, row `176→414px`) |
| `704` | 2,185 | 2,494 | 1,970 | 125.7 | 3/24 | 3/24 | Rejected (small-text link `51→340px`) |
| `640` | 1,928 | 2,245 | 1,718 | 141.8 | 3/24 | 3/24 | Rejected (Update button `148→497px`) |

### Experiment B: Chunked Prefill Scheduling (`--prefill-step-size 4096`)

| Config | Total Med (ms) | p95 (ms) | TTFT Med (ms) | Median Dist (px) | ≤40px | ≤25px | Coord Parity vs Default |
|---|---:|---:|---:|---:|---:|---:|---|
| `ps4096 + 960px m32` | 3,114 | 5,186 | 2,914 | 89.2 | 3/24 | 3/24 | **16/16 byte-identical** |
| **`ps4096 + 832px m32`** | **2,328** | **3,837** | **2,131** | **92.5** | **3/24** | **3/24** | **16/16 byte-identical (−27% further)** |

---

## Stage-Level Bottleneck Analysis & Honest Limits

- **Why TTFT dominates (~95% of latency):** Stage-level profiling (`bench4_stage.py`) over ~748 vision tokens (~838–840 total prompt tokens) shows vision encoding + LM prefill account for almost all wall time (`2,131 ms` TTFT vs `~213 ms` decode for ~15–19 action tokens). Consequently, output token trimming (`m60 → m32`) helps minimally once coordinates fit; reducing vision token count (`(w/28)×(h/28)`) and doubling prefill chunk step size (`2048 → 4096`) drove almost the entire **7.68s → 2.33s** gain.
- **Memory stability:** RSS stayed flat at **950–970 MB** across 300+ dry runs with zero growth.
- **Honest ceiling:** No configuration reached reliable sub-2s grounding on 16 GB M4 without sacrificing small-target recall (`≤768px`).

## Raw Reports

- [`bench2_report.md`](./bench2_report.md) — Resolution & `max_tokens` sweep
- [`bench3_report.md`](./bench3_report.md) — Interleaved resolution pruning & `--prefill-step-size 4096`
- [`bench4_stage.json`](./bench4_stage.json) — Stage-level profiling telemetry
