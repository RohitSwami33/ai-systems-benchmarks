# UI-TARS latency benchmark v2 (dry-run, 2026-10-11)
Servers: UI-TARS-2B-MLX-4bit :8081 (default flags), SemLF Qwen3.5-9B :8080 (unchanged).
Fixed: JPEG q80, GROUNDING prompt, temp 0.0. Labels: `labels.json` (manual, ±15).
Method: streaming SSE per run → prep / TTFT≈prefill / gen / parse / total. No clicks, no live captures.

## Result table (8 labeled cases × 3 reps = 24 runs/config; SemLF 8×2 = 16)
| cfg | total med | total p95 | prep | TTFT med | gen med | dist med | ≤40 | ≤25 | malformed |
|---|---|---|---|---|---|---|---|---|---|
| uitars 1280 m60 (baseline) | 7682 | 8488 | 25 | 7459 | 217 | 87.2 | 6/24 | 3/24 | 0 |
| uitars 1120 m60 | 5945 | 7267 | 33 | 5715 | 217 | 87.4 | 3/24 | 3/24 | 0 |
| uitars 960 m60 | 4227 | 4582 | 26 | 4016 | 214 | 89.2 | 3/24* | 3/24 | 0 |
| uitars 960 m32 | 4173 | 4788 | 22 | 3957 | 213 | 89.2 | 3/24* | 3/24 | 0 |
| uitars 960 m20 | 4267 | 4766 | 25 | 4054 | 214 | 89.2 | 3/24* | 3/24 | 0 |
| uitars 960 m12 | — | — | — | — | — | — | 0 | 0 | 24/24 REJECTED |
| semlf ref 1280 (anchor) | 7905 | 13599 | 16 | n/a | n/a | 102.7 | 4/16 | 0/16 | 0 |

*960 ≤40 shows 3 not 6: Open-button case moved 37→40.3 (rounding displays 40, threshold is strict) — borderline, within label noise (±15).
All times ms. Memory: :8081 RSS 961→953 MB across the run (2.2 GB weights mmap'd). No rep0/rep1-2 split (identical image+prompt reps show no prefix-cache speedup).

## Decisions
- ACCEPT 960px: −45% total (7.7s→4.2s), accuracy unchanged within noise (per-case dists move ±, median 87→89; 960 strictly better on 2 cases, borderline on 1).
- ACCEPT m32: outputs byte-identical to m60 (cap never binds; real outputs ~15 tokens). m20 also identical but thinner margin — not recommended.
- REJECT m12: 24/24 truncated mid-coordinate (`...>(354,`), 100% malformed.
- Accuracy note: both models miss the same 3 cases by ~150–220 (reel_row, newtab, tabs) → ambiguous instructions/labels, not a UI-TARS regression. UI-TARS dist ≤ SemLF on 6/8 cases.

## Recommended config: 960px + max_tokens 32
Breakdown: prep ~22ms + TTFT ~4.0s + gen ~0.2s + parse <1ms ≈ 4.2s median, 4.8s p95.
Residual: TTFT (vision prefill) is 95% of latency. Next levers (not applied): server `--prefill-step-size`, smaller `min_pixels`, 768px trial.

## Reproduce
```
curl -s http://127.0.0.1:8081/health && curl -s http://127.0.0.1:8080/health
python3 ~/Documents/Hermes/uitars-test/uitars_bench2.py --reps 3
# outputs: bench2_results.json (per-run), bench2_summary.json (per-config)
```
Single dry-run grounding at recommended settings:
```
python3 -c "import sys; sys.path.insert(0,'$HOME/Documents/Hermes/uitars-test');
from uitars_bench2 import uitars_stream; import json;
print(json.dumps(uitars_stream('the Open button','$HOME/Documents/Hermes/semlf_shot.png',960,32), indent=1)[:400])"
```
