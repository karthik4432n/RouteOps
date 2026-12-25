"""Benchmark runner for RouteOps v2 across all_small, all_large, and routeops.

Runs in offline Mock Mode by default (for CI). Pass --live to use GROQ_API_KEY
from config/.env / environment without ever printing or logging the key.
Supports per-model pacing (6.5s for 10 RPM Groq tier) and checkpoint/resume.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Callable

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings, load_settings
from app.main import create_app
from app.router import RouterProviderError, call_model

DEFAULT_MIN_INTERVAL_S = 6.5
MEDIUM_MIN_INTERVAL_S = 15.0
RATE_LIMIT_COOLDOWN_S = 65.0
CONNECT_RETRY_SLEEP_S = 30.0
MAX_CONNECT_RETRIES = 2
PROGRESS_PATH = ROOT_DIR / "docs" / ".benchmark-progress.json"
ROUTEOPS_BENCH_DB = ROOT_DIR / "docs" / ".benchmark-routeops.db"


class ModelPacer:
    """Enforces a minimum interval between uncached calls to the same model."""

    def __init__(
        self,
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        per_model_intervals: dict[str, float] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_s = min_interval_s
        self.per_model_intervals = per_model_intervals or {}
        self.clock = clock
        self.sleeper = sleeper
        self._last_call: dict[str, float] = {}

    def wait_if_needed(self, model: str) -> float:
        """Sleep if needed before calling `model`, and return seconds slept."""
        interval = self.per_model_intervals.get(model, self.min_interval_s)
        now = self.clock()
        slept = 0.0
        last = self._last_call.get(model)
        if last is not None:
            elapsed = now - last
            if elapsed < interval:
                slept = interval - elapsed
                self.sleeper(slept)
        self._last_call[model] = self.clock()
        return slept


def check_quality(answer: str, checks: dict[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate an answer against deterministic quality checks."""
    failures: list[str] = []
    text = (answer or "").strip()

    if "min_length" in checks and len(text) < int(checks["min_length"]):
        failures.append(f"min_length<{checks['min_length']}")

    if "max_words" in checks:
        words = len(text.split())
        if words > int(checks["max_words"]):
            failures.append(f"max_words>{checks['max_words']} ({words})")

    if "contains" in checks:
        lower = text.lower()
        for sub in checks["contains"]:
            if str(sub).lower() not in lower:
                failures.append(f"missing:{sub}")

    if "regex" in checks and not re.search(str(checks["regex"]), text):
        failures.append(f"regex_mismatch:{checks['regex']}")

    if checks.get("json_valid"):
        candidate = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL
        ).strip()
        try:
            json.loads(candidate)
        except ValueError:
            failures.append("invalid_json")

    return len(failures) == 0, failures


def _highest_priced_tier(settings: Settings) -> str:
    """Return the tier with the highest combined per-1M token rate."""
    return max(
        settings.pricing.keys(),
        key=lambda t: settings.pricing[t].input_per_1m + settings.pricing[t].output_per_1m,
    )


def finalize_strategy_metrics(
    *,
    records: list[dict[str, Any]],
    total_cases: int,
    error: str | None = None,
) -> dict[str, Any]:
    """Aggregate strategy metrics accurately, including on partial/error runs."""
    completed = len(records)
    latencies = [float(r["latency_ms"]) for r in records]
    total_cost = round(sum(float(r["cost"]) for r in records), 8)
    total_prem = round(sum(float(r["premium_baseline_cost"]) for r in records), 8)
    saved = round(total_prem - total_cost, 8)
    saved_pct = round((saved / total_prem) * 100.0, 2) if total_prem > 0 else 0.0

    passed = sum(1 for r in records if r["quality_passed"])
    quality_pct = round((passed / completed) * 100.0, 2) if completed > 0 else 0.0

    tier_dist = {"cached": 0, "small": 0, "medium": 0, "large": 0, "clarify": 0}
    for r in records:
        t = r.get("tier", "small")
        tier_dist[t] = tier_dist.get(t, 0) + 1

    out: dict[str, Any] = {
        "completed_cases": completed,
        "total_cases": total_cases,
        "total_estimated_cost": total_cost,
        "premium_baseline_cost": total_prem,
        "cost_saved_vs_premium_usd": saved,
        "cost_saved_vs_premium_percent": saved_pct,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "quality_pass_count": passed,
        "quality_pass_percent": quality_pct,
        "cache_hits": sum(1 for r in records if r.get("cache_hit")),
        "escalations": sum(1 for r in records if r.get("escalated")),
        "truncations": sum(1 for r in records if r.get("truncated")),
        "tier_distribution": tier_dist,
        "failed_cases": [
            {"id": r["id"], "category": r["category"], "failures": r["quality_failures"]}
            for r in records
            if not r["quality_passed"]
        ],
        "tier_mismatches": [
            {
                "id": r["id"],
                "category": r["category"],
                "expected": r["expected_tier"],
                "actual": r["tier"],
                "score": r.get("routing_score"),
            }
            for r in records
            if r.get("expected_tier") and r["tier"] != r["expected_tier"] and not r.get("escalated")
        ],
        "escalation_events": [
            {
                "id": r["id"],
                "from": r.get("escalated_from"),
                "to": r["tier"],
                "reason": r.get("escalation_reason"),
            }
            for r in records
            if r.get("escalated")
        ],
    }
    if error:
        out["error"] = error
    return out


def _save_progress(progress_path: Path, state: dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _load_progress(progress_path: Path, expected_mode: str) -> dict[str, Any]:
    if progress_path.exists():
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        if data.get("mode") == expected_mode:
            return data
    return {"mode": expected_mode, "strategies": {"all_small": [], "all_large": [], "routeops": []}}


def _is_429(err_msg: str) -> bool:
    return "429" in err_msg or "rate limit" in err_msg.lower()


def _is_connect_error(err_msg: str) -> bool:
    low = err_msg.lower()
    return "connecterror" in low or "network error" in low or "timeout" in low


def _run_single_model_strategy(
    cases: list[dict[str, Any]],
    tier: str,
    strat_name: str,
    settings: Settings,
    pacer: ModelPacer | None,
    progress_state: dict[str, Any],
    progress_path: Path,
    live: bool,
    cooldown_s: float = RATE_LIMIT_COOLDOWN_S,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = progress_state["strategies"].setdefault(strat_name, [])
    done_ids = {r["id"] for r in records}
    model = getattr(settings, f"{tier}_model")

    for idx, case in enumerate(cases, start=1):
        if case["id"] in done_ids:
            continue

        retried_429 = False
        connect_retries = 0
        while True:
            if pacer is not None:
                pacer.wait_if_needed(model)
            t0 = time.perf_counter()
            try:
                res = asyncio.run(call_model(case["prompt"], tier, settings))
                break
            except RouterProviderError as exc:
                err_str = str(exc)
                if live and _is_429(err_str) and not retried_429:
                    retried_429 = True
                    print(
                        f"[{strat_name} {idx}/{len(cases)}] {case['id']} hit 429; waiting {cooldown_s:.0f}s once...",
                        flush=True,
                    )
                    time.sleep(cooldown_s)
                    continue
                if live and _is_connect_error(err_str) and connect_retries < MAX_CONNECT_RETRIES:
                    connect_retries += 1
                    print(
                        f"[{strat_name} {idx}/{len(cases)}] {case['id']} ConnectError; retry {connect_retries}/{MAX_CONNECT_RETRIES} after {CONNECT_RETRY_SLEEP_S:.0f}s...",
                        flush=True,
                    )
                    time.sleep(CONNECT_RETRY_SLEEP_S)
                    continue
                return finalize_strategy_metrics(
                    records=records, total_cases=len(cases), error=err_str
                )

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cost = settings.pricing[tier].estimate_cost(res.input_tokens, res.output_tokens)
        prem = settings.premium_baseline_cost(res.input_tokens, res.output_tokens)
        ok, errs = check_quality(res.answer, case.get("quality_checks", {}))

        rec = {
            "id": case["id"],
            "category": case["category"],
            "tier": tier,
            "model": res.model,
            "cache_hit": False,
            "escalated": False,
            "truncated": res.truncated,
            "latency_ms": lat_ms,
            "cost": cost,
            "premium_baseline_cost": prem,
            "quality_passed": ok,
            "quality_failures": errs,
        }
        records.append(rec)
        done_ids.add(case["id"])
        _save_progress(progress_path, progress_state)
        print(
            f"[{strat_name} {idx}/{len(cases)}] {case['id']} ok ({lat_ms:.0f}ms, pass={ok})",
            flush=True,
        )

    return finalize_strategy_metrics(records=records, total_cases=len(cases))


def _run_routeops_strategy(
    cases: list[dict[str, Any]],
    settings: Settings,
    pacer: ModelPacer | None,
    progress_state: dict[str, Any],
    progress_path: Path,
    db_path: Path,
    live: bool,
    cooldown_s: float = RATE_LIMIT_COOLDOWN_S,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = progress_state["strategies"].setdefault("routeops", [])
    done_ids = {r["id"] for r in records}

    bench_settings = replace(
        settings,
        db_path=db_path,
        rate_limit_requests=max(1000, len(cases) * 4),
    )
    client = TestClient(create_app(settings_override=bench_settings))

    for idx, case in enumerate(cases, start=1):
        if case["id"] in done_ids:
            continue

        retried_429 = False
        connect_retries = 0
        while True:
            if pacer is not None:
                # Predict likely model for pacing on uncached calls; cache hits/clarify skip sleep
                from app.router import score_complexity

                assessment = score_complexity(case["prompt"])
                if assessment.action == "route":
                    likely_model = getattr(settings, f"{assessment.tier}_model")
                    if client.app.state.cache.lookup(case["prompt"]) is None:
                        pacer.wait_if_needed(likely_model)

            resp = client.post("/api/route", json={"prompt": case["prompt"]})
            if resp.status_code < 400:
                break

            detail = resp.json().get("detail", f"HTTP {resp.status_code}")
            if live and _is_429(detail) and not retried_429:
                retried_429 = True
                print(
                    f"[routeops {idx}/{len(cases)}] {case['id']} hit 429; waiting {cooldown_s:.0f}s once...",
                    flush=True,
                )
                time.sleep(cooldown_s)
                continue
            if live and _is_connect_error(detail) and connect_retries < MAX_CONNECT_RETRIES:
                connect_retries += 1
                print(
                    f"[routeops {idx}/{len(cases)}] {case['id']} ConnectError; retry {connect_retries}/{MAX_CONNECT_RETRIES} after {CONNECT_RETRY_SLEEP_S:.0f}s...",
                    flush=True,
                )
                time.sleep(CONNECT_RETRY_SLEEP_S)
                continue
            return finalize_strategy_metrics(
                records=records, total_cases=len(cases), error=detail
            )

        data = resp.json()
        ok, errs = check_quality(data.get("answer", ""), case.get("quality_checks", {}))

        rec = {
            "id": case["id"],
            "category": case["category"],
            "expected_tier": case.get("expected_tier"),
            "tier": data.get("tier", "small"),
            "model": data.get("model"),
            "cache_hit": bool(data.get("cache_hit")),
            "escalated": bool(data.get("escalated")),
            "escalated_from": data.get("escalated_from"),
            "escalation_reason": data.get("escalation_reason"),
            "truncated": bool(data.get("truncated")),
            "routing_score": data.get("routing_score"),
            "latency_ms": float(data.get("latency_ms", 0.0)),
            "cost": float(data.get("cost", 0.0)),
            "premium_baseline_cost": float(data.get("premium_baseline_cost", 0.0)),
            "quality_passed": ok,
            "quality_failures": errs,
        }
        records.append(rec)
        done_ids.add(case["id"])
        _save_progress(progress_path, progress_state)
        print(
            f"[routeops {idx}/{len(cases)}] {case['id']} tier={rec['tier']} hit={rec['cache_hit']} esc={rec['escalated']} ({rec['latency_ms']:.0f}ms, pass={ok})",
            flush=True,
        )

    return finalize_strategy_metrics(records=records, total_cases=len(cases))


def run_benchmark(
    *,
    live: bool = False,
    resume: bool = False,
    cases_path: Path | None = None,
    json_out: Path | None = None,
    md_out: Path | None = None,
    progress_path: Path | None = None,
    routeops_db_path: Path | None = None,
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
) -> dict[str, Any]:
    """Run all 3 benchmark strategies and write JSON + Markdown reports."""
    cases_file = cases_path or (ROOT_DIR / "config" / "benchmark_cases.json")
    with cases_file.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    base_settings = load_settings()
    if not live:
        settings = replace(base_settings, groq_api_key="")
    else:
        if base_settings.mock_mode:
            raise RuntimeError("GROQ_API_KEY is not set; cannot run --live benchmark.")
        settings = base_settings

    expected_mode = "live_groq" if live else "mock"
    prog_file = progress_path or PROGRESS_PATH
    if not resume:
        if prog_file.exists():
            prog_file.unlink()
        if routeops_db_path is None and ROUTEOPS_BENCH_DB.exists():
            ROUTEOPS_BENCH_DB.unlink()

    progress_state = _load_progress(prog_file, expected_mode) if resume else {
        "mode": expected_mode,
        "strategies": {"all_small": [], "all_large": [], "routeops": []},
    }
    pacer = (
        ModelPacer(
            min_interval_s=min_interval_s,
            per_model_intervals={settings.medium_model: MEDIUM_MIN_INTERVAL_S},
        )
        if live
        else None
    )
    premium_tier = _highest_priced_tier(settings)

    all_small = _run_single_model_strategy(
        cases, "small", "all_small", settings, pacer, progress_state, prog_file, live
    )
    all_large = _run_single_model_strategy(
        cases, "large", "all_large", settings, pacer, progress_state, prog_file, live
    )

    if routeops_db_path is not None:
        routeops = _run_routeops_strategy(
            cases, settings, pacer, progress_state, prog_file, routeops_db_path, live
        )
    elif live:
        routeops = _run_routeops_strategy(
            cases, settings, pacer, progress_state, prog_file, ROUTEOPS_BENCH_DB, live
        )
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            routeops = _run_routeops_strategy(
                cases, settings, pacer, progress_state, prog_file, Path(tmpdir) / "bench.db", live
            )

    all_large_cost = float(all_large["total_estimated_cost"])
    for strat in (all_small, all_large, routeops):
        if all_large_cost > 0:
            vs_large = round(((all_large_cost - strat["total_estimated_cost"]) / all_large_cost) * 100.0, 2)
        else:
            vs_large = 0.0
        strat["cost_vs_all_large_percent"] = vs_large

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live_groq" if live else "mock",
        "total_cases": len(cases),
        "models": {
            "small": settings.small_model,
            "medium": settings.medium_model,
            "large": settings.large_model,
            "premium_baseline_tier": premium_tier,
        },
        "strategies": {
            "all_small": all_small,
            "all_large": all_large,
            "routeops": routeops,
        },
    }

    out_json = json_out or (ROOT_DIR / "docs" / "benchmark-results.json")
    out_md = md_out or (ROOT_DIR / "docs" / "BENCHMARK.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# RouteOps v2 Benchmark Results",
        "",
        f"- **Mode:** `{'LIVE GROQ' if live else 'MOCK MODE (offline)'}`",
        f"- **Date:** {report['generated_at'][:10]} (Pricing source: Groq models/pricing page, checked Dec 2026; estimated USD)",
        f"- **Cases:** {len(cases)} prompts (`config/benchmark_cases.json`)",
        f"- **Models:** small=`{settings.small_model}`, medium=`{settings.medium_model}`, large=`{settings.large_model}`",
        f"- **Premium savings baseline:** highest-priced configured tier (`{premium_tier}` = `{getattr(settings, f'{premium_tier}_model')}`), computed per request from token usage",
        "",
        "| Strategy | Completed | Est. Total Cost | Saved vs Premium % | Saved vs all_large % | Median Latency | Quality Pass % | Cache Hits | Escalations | Tier Distribution |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for strat_name in ("all_small", "all_large", "routeops"):
        m = report["strategies"][strat_name]
        td = m["tier_distribution"]
        td_str = f"C:{td.get('cached', 0)} S:{td.get('small', 0)} M:{td.get('medium', 0)} L:{td.get('large', 0)}"
        comp = f"{m['completed_cases']}/{m['total_cases']}"
        err_note = f" *(stopped: {m['error'][:80]})*" if m.get("error") else ""
        md_lines.append(
            f"| `{strat_name}` | {comp} | ${m['total_estimated_cost']:.6f} | {m['cost_saved_vs_premium_percent']:.1f}% | "
            f"{m['cost_vs_all_large_percent']:.1f}% | {m['median_latency_ms']:.2f} ms | "
            f"{m['quality_pass_percent']:.1f}% ({m['quality_pass_count']}/{m['completed_cases']}) | "
            f"{m['cache_hits']} | {m['escalations']} | {td_str}{err_note} |"
        )
    md_lines.extend(
        [
            "",
            "> **Note:** All costs are estimates from `config/.env.example`. `Quality Pass %` is `passed / completed` (`Completed` shown separately). `Saved vs Premium %` compares each strategy's estimated cost against running the highest-priced configured model (`premium_baseline_cost`) on the same token volume.",
        ]
    )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def run_routeops_v2_live(
    *,
    resume: bool = True,
    cases_path: Path | None = None,
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
) -> dict[str, Any]:
    """Run ONLY routeops_v2 live against Groq and merge with historical v1 baseline."""
    cases_file = cases_path or (ROOT_DIR / "config" / "benchmark_cases.json")
    with cases_file.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    settings = load_settings()
    if settings.mock_mode:
        raise RuntimeError("GROQ_API_KEY is not set; cannot run --v2-only live benchmark.")

    v2_prog = ROOT_DIR / "docs" / ".benchmark-v2-progress.json"
    v2_db = ROOT_DIR / "docs" / ".benchmark-v2.db"
    if not resume:
        if v2_prog.exists():
            v2_prog.unlink()
        if v2_db.exists():
            v2_db.unlink()

    progress_state = _load_progress(v2_prog, "live_groq_v2") if resume else {
        "mode": "live_groq_v2",
        "strategies": {"routeops": []},
    }
    pacer = ModelPacer(min_interval_s=min_interval_s)

    v2_metrics = _run_routeops_strategy(
        cases, settings, pacer, progress_state, v2_prog, v2_db, live=True
    )

    out_json = ROOT_DIR / "docs" / "benchmark-results.json"
    out_md = ROOT_DIR / "docs" / "BENCHMARK.md"
    existing = json.loads(out_json.read_text(encoding="utf-8"))

    all_large_cost = float(existing["strategies"]["all_large"]["total_estimated_cost"])
    if all_large_cost > 0:
        v2_metrics["cost_vs_all_large_percent"] = round(
            ((all_large_cost - v2_metrics["total_estimated_cost"]) / all_large_cost) * 100.0, 2
        )
    else:
        v2_metrics["cost_vs_all_large_percent"] = 0.0

    existing["v2_generated_at"] = datetime.now(timezone.utc).isoformat()
    existing["v2_models"] = {
        "small": f"{settings.small_model} (cap {settings.max_output_tokens['small']}, low)",
        "medium": f"{settings.medium_model} (cap {settings.max_output_tokens['medium']}, medium)",
        "large": f"{settings.large_model} (cap {settings.max_output_tokens['large']}, high)",
        "premium_baseline_tier": "large",
    }
    existing["strategies"]["routeops_v2"] = v2_metrics
    out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    v1_strats = existing["strategies"]
    md_lines = [
        "# RouteOps Benchmark Results (Live Groq)",
        "",
        "## Flaw Story: Why v2 Changed Default Tiers",
        "- **v1 Finding (2026-12-25):** Using `qwen/qwen3.8-27b` (`$0.80/$4.00` per 1M) as `medium` caused a cost inversion (`$0.066412` vs `all_large` `$0.018924`) because Qwen's reasoning tokens hit the 900-token cap and escalated 11 times.",
        "- **v2 Fix (2026-12-25):** Switched `small` (`cap 500, reasoning_effort=low`) and `medium` (`cap 900, reasoning_effort=medium`) to `openai/gpt-oss-20b` (`$0.17/$0.36`), keeping `large` as `openai/gpt-oss-120b` (`cap 1200, reasoning_effort=high`, `$0.33/$0.71` = premium baseline).",
        "",
        "## Historical v1 Baseline (2026-12-25, small cap 300 / medium qwen3.8-27b / large cap 1200)",
        "",
        "| Strategy | Completed | Est. Total Cost | Saved vs Premium % | Saved vs all_large % | Median Latency | Quality Pass % | Cache Hits | Escalations | Tier Distribution |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sname in ("all_small", "all_large", "routeops"):
        m = v1_strats[sname]
        td = m["tier_distribution"]
        td_str = f"C:{td.get('cached', 0)} S:{td.get('small', 0)} M:{td.get('medium', 0)} L:{td.get('large', 0)}"
        md_lines.append(
            f"| `{sname}` | {m['completed_cases']}/{m['total_cases']} | ${m['total_estimated_cost']:.6f} | "
            f"{m['cost_saved_vs_premium_percent']:.1f}% | {m.get('cost_vs_all_large_percent', 0.0):.1f}% | "
            f"{m['median_latency_ms']:.2f} ms | {m['quality_pass_percent']:.1f}% ({m['quality_pass_count']}/{m['completed_cases']}) | "
            f"{m['cache_hits']} | {m['escalations']} | {td_str} |"
        )

    m2 = v2_metrics
    td2 = m2["tier_distribution"]
    td2_str = f"C:{td2.get('cached', 0)} S:{td2.get('small', 0)} M:{td2.get('medium', 0)} L:{td2.get('large', 0)}"
    err2 = f" *(stopped: {m2['error'][:80]})*" if m2.get("error") else ""
    md_lines.extend(
        [
            "",
            f"## v2 Tier Fix Run ({existing['v2_generated_at'][:10]}, gpt-oss-20b 500/900 + gpt-oss-120b 1200)",
            "",
            "| Strategy | Completed | Est. Total Cost | Saved vs Premium % | Saved vs all_large % | Median Latency | Quality Pass % | Cache Hits | Escalations | Tier Distribution |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            f"| `routeops_v2` | {m2['completed_cases']}/{m2['total_cases']} | ${m2['total_estimated_cost']:.6f} | "
            f"{m2['cost_saved_vs_premium_percent']:.1f}% | {m2['cost_vs_all_large_percent']:.1f}% | "
            f"{m2['median_latency_ms']:.2f} ms | {m2['quality_pass_percent']:.1f}% ({m2['quality_pass_count']}/{m2['completed_cases']}) | "
            f"{m2['cache_hits']} | {m2['escalations']} | {td2_str}{err2} |",
            "",
            "> **Note:** All costs are estimates from `config/.env.example` (Groq pricing page, checked Dec 2026). `all_small` and `all_large` are historical baselines from the initial live run (`all_small` used cap `300`, `all_large` used cap `1200`).",
        ]
    )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RouteOps 50-case benchmark.")
    parser.add_argument("--live", action="store_true", help="Run against live Groq API using GROQ_API_KEY.")
    parser.add_argument("--resume", action="store_true", help="Resume from progress checkpoint.")
    parser.add_argument("--v2-only", action="store_true", help="Run ONLY routeops_v2 live and merge into BENCHMARK.md.")
    args = parser.parse_args()
    if args.v2_only:
        report = run_routeops_v2_live(resume=args.resume)
        m = report["strategies"]["routeops_v2"]
        print(
            f"routeops_v2 complete: {m['completed_cases']}/{m['total_cases']} done, cost=${m['total_estimated_cost']:.6f}, "
            f"saved_vs_prem={m['cost_saved_vs_premium_percent']:.1f}%, vs_all_large={m['cost_vs_all_large_percent']:.1f}%, "
            f"median={m['median_latency_ms']}ms, pass={m['quality_pass_percent']}%, hits={m['cache_hits']}, esc={m['escalations']}"
        )
        return
    report = run_benchmark(live=args.live, resume=args.resume)
    print(f"Benchmark complete ({report['mode']}): {report['total_cases']} cases")
    for k, v in report["strategies"].items():
        err = f" ERROR={v['error']}" if v.get("error") else ""
        print(
            f"  {k}: {v['completed_cases']}/{v['total_cases']} done, cost=${v['total_estimated_cost']:.6f}, "
            f"saved_vs_prem={v['cost_saved_vs_premium_percent']:.1f}%, median={v['median_latency_ms']}ms, "
            f"pass={v['quality_pass_percent']}%, hits={v['cache_hits']}, esc={v['escalations']}{err}"
        )


if __name__ == "__main__":
    main()
