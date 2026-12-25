# RouteOps Benchmark Results (Live Groq)

## Flaw Story: Why v2 Changed Default Tiers
- **v1 Finding (2026-12-25):** Using `qwen/qwen3.8-27b` (`$0.80/$4.00` per 1M) as `medium` caused a cost inversion (`$0.066412` vs `all_large` `$0.018924`) because Qwen's reasoning tokens hit the 900-token cap and escalated 11 times.
- **v2 Fix (2026-12-25):** Switched `small` (`cap 500, reasoning_effort=low`) and `medium` (`cap 900, reasoning_effort=medium`) to `openai/gpt-oss-20b` (`$0.17/$0.36`), keeping `large` as `openai/gpt-oss-120b` (`cap 1200, reasoning_effort=high`, `$0.33/$0.71` = premium baseline).

## Historical v1 Baseline (2026-12-25, small cap 300 / medium qwen3.8-27b / large cap 1200)

| Strategy | Completed | Est. Total Cost | Saved vs Premium % | Saved vs all_large % | Median Latency | Quality Pass % | Cache Hits | Escalations | Tier Distribution |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_small` | 50/50 | $0.004282 | 89.9% | 77.4% | 847.66 ms | 84.0% (42/50) | 0 | 0 | C:0 S:50 M:0 L:0 |
| `all_large` | 50/50 | $0.018924 | 81.3% | 0.0% | 1049.61 ms | 100.0% (50/50) | 0 | 0 | C:0 S:0 M:0 L:50 |
| `routeops` | 50/50 | $0.066412 | 50.3% | -250.9% | 1039.47 ms | 100.0% (50/50) | 5 | 13 | C:5 S:17 M:9 L:19 |

## v2 Tier Fix Run (2026-12-25, gpt-oss-20b 500/900 + gpt-oss-120b 1200)

| Strategy | Completed | Est. Total Cost | Saved vs Premium % | Saved vs all_large % | Median Latency | Quality Pass % | Cache Hits | Escalations | Tier Distribution |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `routeops_v2` | 8/50 | $0.000277 | 48.9% | 98.5% | 754.81 ms | 100.0% (8/8) | 0 | 0 | C:0 S:8 M:0 L:0 *(stopped: Groq API HTTP 429 for model 'openai/gpt-oss-20b': Rate limit reached for model `)* |

> **Note:** All costs are estimates from `config/.env.example` (Groq pricing page, checked Dec 2026). `all_small` and `all_large` are historical baselines from the initial live run (`all_small` used cap `300`, `all_large` used cap `1200`).
