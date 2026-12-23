# UI-TARS optimization round 3 (dry-run, 2026-10-11)
Scope: `uitars-test/` only. :8080 SemLF untouched. No clicks. Prior runs/artifacts preserved
(`bench2_*` recommended config 960px/m32/default-server remains on disk, unchanged).

Labels: `labels.json` (8 cases: small controls + similar distractors, manual ±15).
Fixed: JPEG q80, GROUNDING prompt, temp 0, UI-TARS-2B-MLX-4bit.
Method: streaming SSE → prep / TTFT≈prefill / gen / parse / total; distances vs labels.

## Experiment A — resolution @ m32 (interleaved order; 8 cases × 3 reps = 24 runs/cfg)
| cfg | total med | p95 | TTFT | dist med | ≤40 | ≤25 | malformed |
|---|---|---|---|---|---|---|---|
| 960 (baseline) | 4287 | 4884 | 4075 | 89.2 | 3/24 | 3/24 | 0 |
| 832 | 3141 | 3531 | 2931 | 92.5 | 3/24 | 3/24 | 0 |
| 768 | 2652 | 3107 | 2438 | 155.4 | 3/24 | 0/24 | 0 |
| 704 | 2185 | 2494 | 1970 | 125.7 | 3/24 | 3/24 | 0 |
| 640 | 1928 | 2245 | 1718 | 141.8 | 3/24 | 3/24 | 0 |

Per-case regressions vs 960: 768 loses SUBMIT (9→466) and reel row (176→414);
704 loses small-text link (51→340); 640 loses Update button (148→497).
832 keeps every threshold count; median dist +3 (noise); letsdoit-link error grows
51→176 (both outside ≤40 — noted, not threshold-breaking).
Sequential-order run showed machine drift (first12 med 2922 → last12 med 1874),
so only the interleaved numbers above are used for decisions.

## Experiment B — `--prefill-step-size` (installed mlx-vlm 0.7.6, default 2048)
Chunked-prefill scheduling only; numerics unaffected (coords identical 16/16 vs default).
Separate :8081 restarts, 960+832 @ m32 interleaved, 24 runs/cfg. Server restored to
default flags afterwards (verified healthy + smoke test).
| cfg | total med | p95 | TTFT | dist med | ≤40 | ≤25 |
|---|---|---|---|---|---|---|
| ps4096 960 | 3114 | 5186 | 2914 | 89.2 | 3/24 | 3/24 |
| ps4096 832 | 2328 | 3837 | 2131 | 92.5 | 3/24 | 3/24 |
≈ −27% vs same size on default prefill, zero accuracy change.

## Processor config (inspected, not changed)
`_qwen_vl_image_kwargs` resolves top-level `min_pixels=3136` / `max_pixels=2116800`
(the 224/224 compat shim in `size` is fully overridden). All test sizes are below
the cap, so client long-edge directly sets vision tokens ≈ (w/28)·(h/28).
No processor-variant serving was needed.

## Memory
:8081 RSS ~950–970 MB throughout (2.2 GB weights mmap'd, 16 GB unified).
No growth across 300+ runs.

## Recommendation
No configuration reaches sub-2s reliably, so no new default is claimed as "2s".
Best validated acceptable config: **832px + m32 + `--prefill-step-size 4096` —
2.3s median / 3.8s p95, accuracy equal to baseline on all threshold counts.**
Accuracy-first alternative: 960px + m32 + ps4096 (3.1s med) if the letsdoit-link
regression at 832 matters to you. 768 and below are rejected (lost small targets).

## Reproduce
```
# A (default server flags)
python3 ~/Documents/Hermes/uitars-test/uitars_bench3A2.py --reps 3
# B: restart :8081 with flag, then run, then restore
kill $(pgrep -f 'mlx_vlm.server.*8081' | head -1)
nohup mlx_vlm.server --model ~/Documents/Hermes/uitars-test/weights/uitars-2b-mlx-4bit --port 8081 --prefill-step-size 4096 > ~/Documents/Hermes/uitars-test/server8081_ps4096.log 2>&1 &
python3 ~/Documents/Hermes/uitars-test/uitars_bench3B.py --tag ps4096 --reps 3
# restore
kill $(pgrep -f 'mlx_vlm.server.*8081' | head -1)
nohup mlx_vlm.server --model ~/Documents/Hermes/uitars-test/weights/uitars-2b-mlx-4bit --port 8081 > ~/Documents/Hermes/uitars-test/server8081.log 2>&1 &
```
