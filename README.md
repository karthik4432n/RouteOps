# RouteOps v2

> **Same answer. Cheaper model. Proof in logs.**

Most LLM apps treat every prompt like it's solving quantum gravity—sending *"What is the capital of France?"* to the biggest, priciest model in the room. RouteOps fixes that with a local semantic cache, a 0–100 complexity router, a quality guard that auto-escalates weak answers, and an SQLite ledger that proves every fraction of a cent saved.

> **Auth & Safety:** Set `ROUTEOPS_API_KEY` in `config/.env` to require `X-API-Key` on all `/api/*` endpoints (with constant-time verification and `sessionStorage` prompt in the dashboard). Leave it empty for local open demo mode. `/health` stays public without secrets. Still use HTTPS and a reverse proxy before any public deployment.

## Live Demo

- **URL:** https://routeops-v2.onrender.com
- **Mode & Cold-Start Note:** The public Render deployment runs in **Mock Demo Mode** (`GROQ_API_KEY` unset) so visitors can test the semantic cache, 0–100 complexity router, logs, and evals safely without burning API quota—answers are clearly labelled `[MOCK MODE ...]` simulations. Hosted on a Render free instance, so the first request after idle may take ~30–60s to wake up.

---

## The 10-Second Story

1. **Easy question** (`"What is the capital of France?"`) → Routes to `small` (`openai/gpt-oss-20b`, low reasoning). Fast, cheap, done.
2. **Similar question** (`"Which city is the capital of France?"`) → **Semantic cache hit!** Returns the cached answer in ~20ms at **$0.00**.
3. **Hard question** (`"Debug this distributed architecture race condition..."`) → Routes to `large` (`openai/gpt-oss-120b`, high reasoning).
4. **Weak or truncated answer** → **Quality guard** catches empty, refused, truncated, or invalid-JSON answers and auto-escalates once to the next tier.

---

## Architecture

```
User Prompt
    │
    ▼
[1. Safety & Vague Check] ──▶ Reject oversized/rate-limited; clarify "Fix it." locally ($0)
    │
    ▼
[2. Versioned Semantic Cache] ──▶ BAAI/bge-small-en-v1.5 + number/negation guards
    │                              └─ Match >= 0.92? ─YES─▶ Return cached answer ($0)
    ▼ NO
[3. 0–100 Complexity Router] ──▶ small (<35) / medium (35–69) / large (>=70)
    │
    ▼
[4. Groq API or Mock Mode] ──▶ Quality Guard ──FAIL──▶ Escalate once & log both
    │ PASS
    ▼
[5. SQLite Logger + Dashboard] ──▶ Store in cache, log latency, tokens & Est. saved vs premium
```

---

## Model Tiers & Roles

| Tier | Role | Default Model | Max Output Cap | Reasoning Effort | Est. Price (In / Out per 1M) |
|---|---|---|---:|---|---:|
| `small` | Fast / cheap | `openai/gpt-oss-20b` | `500` | `low` | `$0.17 / $0.36` |
| `medium` | Quality specialist | `openai/gpt-oss-20b` | `900` | `medium` | `$0.17 / $0.36` |
| `large` | Hard reasoning | `openai/gpt-oss-120b` | `1200` | `high` | `$0.33 / $0.71` |

*(Optional specialist via `.env`: `qwen/qwen3.8-27b` — preview model, not default due to higher `$0.80/$4.00` pricing and reasoning-token truncation.)*

---

## What's Inside

- **Versioned Semantic Cache**: Lazily loads `fastembed` (`BAAI/bge-small-en-v1.5`), falling back to `sentence-transformers` or `lexical_fallback` (clearly labelled in the API & UI). Enforces number/date and negation guards so `"Q1 2025"` vs `"Q1 2026"` or `"Enable X"` vs `"Do NOT enable X"` never falsely collide.
- **Quality Guard + Auto-Escalation**: Catches empty, truncated, invalid-JSON, or refusal responses on `small`/`medium` and escalates once, logging both attempts and never caching refusals or clarifications.
- **52-Case Adversarial Evals**: Tests task reading, tool choice traps, retry behaviour, final answers (including conflicting constraints like `"Prove P != NP in exactly 1 word."`), and cache guards (`52 / 52` = `100.0%` offline).
- **Request IDs & Structured JSON Logs**: Every `/api/route` request gets a UUID `request_id` (returned in JSON, `X-Request-ID` header, SQLite `request_logs`, and Logs UI) and emits a single JSON access log line (`request_id`, `tier`, `model`, `cache_hit`, `latency_ms`, `cost`, `escalated` — never prompt text or keys).
- **Dark-Mode Dashboard**: Charcoal + muted-blue UI with **Try it** (animated route pulse, cost bars, similarity meter, safe markdown), **Logs** (tier distribution bar, saved mini-bars, safe reset), and **Evals** (score ring + category bars).

---

## Honest Live Benchmark Summary

All numbers below are from live Groq runs on **2026-12-25** using estimated pricing from `config/.env.example` (see [docs/BENCHMARK.md](docs/BENCHMARK.md) for full details):

- **`all_small` (v1 baseline, cap 300)**: **84.0% quality (`42/50`)** at `$0.004282` (`89.9%` saved vs premium) — 24 truncations showed that a 300-token cap on `gpt-oss-20b` hurts harder tasks.
- **`all_large` (baseline, cap 1200)**: **100.0% quality (`50/50`)** at `$0.018924` (`81.3%` saved vs v1 premium).
- **`routeops` (v1 with `qwen/qwen3.8-27b` medium)**: **100.0% quality (`50/50`)** and **5/5 cache hits (`14–44ms`, `$0`)**, but cost **`$0.066412`** (`-250.9%` vs `all_large`) due to Qwen's higher price and 11 reasoning truncations.
- **`routeops_v2` (v2 tier fix: `gpt-oss-20b` 500/900 + `gpt-oss-120b` 1200)**: **100.0% quality (`8/8`)**, `0` escalations, `98.5%` cheaper than `all_large` on the first 8 cases before hitting Groq's **100 RPD** daily quota on `openai/gpt-oss-20b` (checkpointed at `8/50`, resume pending).

---

## Quick Start

1. **Create & activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run in Mock Mode (no API key needed)** or copy `config/.env.example` to `config/.env` and add your `GROQ_API_KEY`:
   ```powershell
   python -m uvicorn app.main:app --reload --port 8000
   ```
4. Open `http://127.0.0.1:8000`.

<details>
<summary>Environment Variables (click to expand)</summary>

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | *(empty)* | Groq API key. Leave empty for offline Mock Mode. |
| `ROUTEOPS_API_KEY` | *(empty)* | Optional API key protecting `/api/*` via `X-API-Key`. |
| `SMALL_MODEL` | `openai/gpt-oss-20b` | Fast/cheap tier model. |
| `MEDIUM_MODEL` | `openai/gpt-oss-20b` | Quality specialist tier model. |
| `LARGE_MODEL` | `openai/gpt-oss-120b` | Hard reasoning tier model. |
| `SMALL_MAX_OUTPUT_TOKENS` | `500` | Max output tokens for `small`. |
| `MEDIUM_MAX_OUTPUT_TOKENS` | `900` | Max output tokens for `medium`. |
| `LARGE_MAX_OUTPUT_TOKENS` | `1200` | Max output tokens for `large`. |
| `CACHE_SIMILARITY_THRESHOLD` | `0.92` | Minimum cosine similarity for a cache hit. |
| `CACHE_TTL_SECONDS` | `3600` | Cache entry time-to-live. |
| `MAX_PROMPT_CHARS` | `4000` | Input length safety limit. |
| `RATE_LIMIT_REQUESTS` | `30` | Requests per window per client. |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window in seconds. |
| `DB_PATH` | `data/routeops.db` | SQLite database path. |

</details>

---

## Commands

```powershell
# Unit & integration tests (23 tests)
python -m unittest discover -s tests -v

# 50-case mock benchmark
python scripts/run_benchmark.py

# 50-case live Groq benchmark (v2 tier fix, resume-capable)
python scripts/run_benchmark.py --live --v2-only --resume
```

---

## Screenshots

### Try it — Semantic Cache Hit (`$0.00`)
![RouteOps Try it tab showing semantic cache hit at $0](docs/screenshots/try-it.png)

### Logs — Tier Distribution & Cost Savings Proof
![RouteOps Logs tab showing tier distribution and saved-per-request proof](docs/screenshots/logs.png)

### Evals — 100% (`52/52`) Adversarial Eval Score
![RouteOps Evals tab showing eval score ring and category breakdown](docs/screenshots/evals.png)

---

## Docker Deploy (Optional)

Run RouteOps in a non-root `python:3.12-slim` container with persistent SQLite storage:

```bash
docker build -t routeops:v2 .
docker run -d -p 8000:8000 \
  -e GROQ_API_KEY=your_groq_key \
  -e ROUTEOPS_API_KEY=your_routeops_api_key \
  -v routeops_data:/app/data \
  routeops:v2
```

For **Render / Railway / Fly.io**: point to the `Dockerfile`, set `GROQ_API_KEY` and `ROUTEOPS_API_KEY` as environment secrets, mount a persistent disk at `/app/data`, and use `/health` as the healthcheck path.

---

## Honest Limits & Next Quests

- **Limits**: Single-process in-memory rate limiter resets on restart (use Redis for multi-worker); token costs are estimates from Groq pricing (Dec 2026); `routeops_v2` live benchmark is paused at `8/50` due to Groq's 100 RPD quota.
- **Next Quests**: Finish the remaining `42/50` `routeops_v2` live benchmark cases with `--resume`, add Redis-backed distributed rate limiting, and stream live responses via SSE.
