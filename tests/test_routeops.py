"""Unit and integration tests for RouteOps v1."""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.cache import SemanticCache
from app.config import load_settings
from app.db import init_db
from app.embeddings import (
    cosine_similarity,
    embed_with_metadata,
    get_embedding_status,
    reset_embedder_for_tests,
)
from app.main import create_app
from app.router import (
    ModelCallResult,
    call_model,
    classify_complexity,
    evaluate_answer_quality,
    score_complexity,
)


class RouteOpsTests(unittest.TestCase):
    """Covers routing tiers, semantic/adversarial cache, versioning, fallback, Groq retry, stats, evals, and safety."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_routeops.db"
        self.env_patch = patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False)
        self.env_patch.start()
        reset_embedder_for_tests()
        self.settings = load_settings(db_path_override=self.db_path)
        self.app = create_app(settings_override=self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.tmpdir.cleanup()

    def test_routing_tiers(self) -> None:
        small_tier, _ = classify_complexity("What is the capital of France?")
        self.assertEqual(small_tier, "small")

        medium_tier, _ = classify_complexity("Summarize how semantic caching works in simple terms.")
        self.assertEqual(medium_tier, "medium")

        plan_tier, _ = classify_complexity("Plan a weekend study schedule for Python.")
        self.assertEqual(plan_tier, "medium")

        large_tier, large_reason = classify_complexity(
            "Debug this distributed architecture race condition and prove why the lock fails."
        )
        self.assertEqual(large_tier, "large")
        self.assertIn("architecture", large_reason)
        self.assertNotIn("architect,", large_reason)

        code_tier, _ = classify_complexity(
            "Fix this error in my code:\n```python\ndef f(x):\n    return x / 0\n```\nWhy does it crash?"
        )
        self.assertEqual(code_tier, "large")

    def test_mock_mode_without_api_key(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["mode"], "mock")

        resp = self.client.post("/api/route", json={"prompt": "What is 2 + 2?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["mock_mode"])
        self.assertIn("[MOCK MODE", data["answer"])
        self.assertEqual(data["tier"], "small")
        self.assertFalse(data["cache_hit"])
        self.assertTrue(data["cost_is_estimate"])

    def test_adversarial_semantic_cache_hits_and_misses(self) -> None:
        # 1. Similar meaning with different words -> HIT
        r1 = self.client.post("/api/route", json={"prompt": "What is the capital of France?"})
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["cache_hit"])

        r2 = self.client.post("/api/route", json={"prompt": "Which city is the capital of France?"})
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        self.assertTrue(d2["cache_hit"])
        self.assertEqual(d2["tier"], "cached")
        self.assertEqual(d2["model"], "cached")
        self.assertEqual(d2["cost"], 0.0)
        self.assertGreaterEqual(d2["similarity"], 0.92)

        # Paraphrase with different words -> HIT
        self.client.post("/api/route", json={"prompt": "Explain semantic caching in simple terms"})
        r_para = self.client.post(
            "/api/route", json={"prompt": "How does semantic caching work in plain English?"}
        )
        self.assertTrue(r_para.json()["cache_hit"])
        self.assertGreaterEqual(r_para.json()["similarity"], 0.92)

        # 2. Different entity -> MISS
        r_entity = self.client.post("/api/route", json={"prompt": "What is the capital of Germany?"})
        self.assertFalse(r_entity.json()["cache_hit"])

        # 3. Negation -> MISS (blocked by negation guard even if cosine is high)
        self.client.post("/api/route", json={"prompt": "Enable semantic caching for this route"})
        r_neg = self.client.post("/api/route", json={"prompt": "Do NOT enable semantic caching for this route"})
        self.assertFalse(r_neg.json()["cache_hit"])

        # 4. Different date / year -> MISS
        self.client.post("/api/route", json={"prompt": "Show revenue for Q1 2025"})
        r_date = self.client.post("/api/route", json={"prompt": "Show revenue for Q1 2026"})
        self.assertFalse(r_date.json()["cache_hit"])

        # 5. Different number -> MISS
        self.client.post("/api/route", json={"prompt": "Set cache TTL to 300 seconds"})
        r_num = self.client.post("/api/route", json={"prompt": "Set cache TTL to 3600 seconds"})
        self.assertFalse(r_num.json()["cache_hit"])

    def test_cache_version_isolation(self) -> None:
        init_db(self.db_path)
        now = time.time()
        emb = embed_with_metadata("What is the capital of Spain?")
        # Insert a fake old-version vector with identical embedding_json
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    prompt, embedding_version, embedding_json, answer, source_tier,
                    source_model, input_tokens, output_tokens, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "What is the capital of Spain?",
                    "old-hashed-v0",
                    json.dumps(emb.vector),
                    "OLD_STALE_ANSWER",
                    "small",
                    "old-model",
                    5,
                    5,
                    now,
                    now + 3600,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        cache = SemanticCache(db_path=self.db_path, similarity_threshold=0.92, ttl_seconds=3600)
        self.assertIsNone(cache.lookup("What is the capital of Spain?"))

    def test_lexical_fallback_labelled_clearly(self) -> None:
        reset_embedder_for_tests()
        real_import = builtins.__import__

        def blocked_import(name, *args, **kwargs):
            if name in ("fastembed", "sentence_transformers"):
                raise ImportError(f"Simulated missing {name}")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=blocked_import):
            resp = self.client.post("/api/route", json={"prompt": "What is Python?"})
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["cache_mode"], "lexical_fallback")
            self.assertEqual(data["embedding_version"], "lexical-v1")

            health = self.client.get("/health").json()
            self.assertEqual(health["cache_mode"], "lexical_fallback")

        reset_embedder_for_tests()

    def test_cache_ttl_expiration(self) -> None:
        init_db(self.db_path)
        short_cache = SemanticCache(db_path=self.db_path, similarity_threshold=0.92, ttl_seconds=1)
        short_cache.store(
            prompt="What is the capital of Italy?",
            answer="Rome",
            source_tier="small",
            source_model="mock",
            input_tokens=6,
            output_tokens=2,
        )
        self.assertIsNotNone(short_cache.lookup("Which city is the capital of Italy?"))
        time.sleep(1.1)
        self.assertIsNone(short_cache.lookup("Which city is the capital of Italy?"))

    def test_stats_money_saved_calculation(self) -> None:
        r1 = self.client.post("/api/route", json={"prompt": "What is the capital of France?"}).json()
        r2 = self.client.post("/api/route", json={"prompt": "Which city is the capital of France?"}).json()
        r3 = self.client.post(
            "/api/route",
            json={"prompt": "Debug this architecture race condition and prove the fix."},
        ).json()

        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["total_requests"], 3)
        self.assertEqual(stats["cache_hits"], 1)
        self.assertAlmostEqual(stats["cache_hit_rate"], 1 / 3, places=3)

        expected_total_cost = round(r1["cost"] + r2["cost"] + r3["cost"], 8)
        expected_premium = round(
            r1["premium_baseline_cost"] + r2["premium_baseline_cost"] + r3["premium_baseline_cost"], 8
        )
        expected_saved = round(expected_premium - expected_total_cost, 8)
        self.assertAlmostEqual(stats["total_cost"], expected_total_cost, places=7)
        self.assertAlmostEqual(stats["premium_baseline_cost"], expected_premium, places=7)
        self.assertAlmostEqual(stats["money_saved"], expected_saved, places=7)
        self.assertEqual(stats["money_saved"], round(stats["premium_baseline_cost"] - stats["total_cost"], 8))

    def test_stats_median_latency_ignores_cold_start_outlier(self) -> None:
        from app.db import log_request

        for lat in (2300.0, 12.0, 18.0):
            log_request(
                self.db_path,
                prompt="Latency sample",
                tier="small",
                model="openai/gpt-oss-20b",
                cache_hit=False,
                similarity=None,
                latency_ms=lat,
                input_tokens=5,
                output_tokens=5,
                estimated_cost=0.00001,
                large_model_cost=0.00002,
                money_saved=0.00001,
                status="ok",
            )
        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["median_latency_ms"], 18.0)
        self.assertGreater(stats["avg_latency_ms"], 700.0)
        self.assertTrue(stats["cost_is_estimate"])

    def test_stats_negative_money_saved_exact_difference(self) -> None:
        from app.db import log_request

        log_request(
            self.db_path,
            prompt="Custom expensive request",
            tier="medium",
            model="custom-model",
            cache_hit=False,
            similarity=None,
            latency_ms=10.0,
            input_tokens=100,
            output_tokens=100,
            estimated_cost=0.005,
            large_model_cost=0.002,
            money_saved=round(0.002 - 0.005, 8),
            status="ok",
        )
        stats = self.client.get("/api/stats").json()
        self.assertAlmostEqual(stats["premium_baseline_cost"], 0.002, places=8)
        self.assertAlmostEqual(stats["total_cost"], 0.005, places=8)
        self.assertAlmostEqual(stats["money_saved"], -0.003, places=8)
        self.assertEqual(stats["money_saved"], round(stats["premium_baseline_cost"] - stats["total_cost"], 8))

    def test_stats_median_latency_ignores_cold_start_outlier(self) -> None:
        from app.db import log_request

        for lat in (2300.0, 12.0, 18.0):
            log_request(
                self.db_path,
                prompt="Latency sample",
                tier="small",
                model="openai/gpt-oss-20b",
                cache_hit=False,
                similarity=None,
                latency_ms=lat,
                input_tokens=5,
                output_tokens=5,
                estimated_cost=0.00001,
                large_model_cost=0.00002,
                money_saved=0.00001,
                status="ok",
            )
        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["median_latency_ms"], 18.0)
        self.assertGreater(stats["avg_latency_ms"], 700.0)

    def test_per_tier_max_output_tokens_passed_to_groq(self) -> None:
        import asyncio

        live_settings = replace(self.settings, groq_api_key="gsk_test_cap")
        resp_len = MagicMock()
        resp_len.status_code = 200
        resp_len.json.return_value = {
            "choices": [{"message": {"content": "Truncated reply"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 300},
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=resp_len)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("app.router.httpx.AsyncClient", return_value=mock_client):
            res = asyncio.run(call_model("Hi", "small", live_settings))

        sent_payload = mock_client.post.call_args.kwargs["json"]
        self.assertEqual(sent_payload["max_tokens"], 500)
        self.assertEqual(sent_payload["reasoning_effort"], "low")
        self.assertTrue(res.truncated)
        self.assertEqual(res.max_output_tokens, 500)

    def test_eval_runner_honest_scores(self) -> None:
        resp = self.client.post("/api/evals/run")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["total_cases"], 52)
        self.assertEqual(
            set(data["by_category"].keys()),
            {"task_reading", "tool_choice", "retry_behaviour", "final_answer", "cache_guard"},
        )
        self.assertEqual(data["passed"], 52)
        self.assertEqual(data["score_percent"], 100.0)
        self.assertEqual(data["passed"] + data["failed"], 52)

    def test_groq_live_retry_and_token_usage_without_key_leak(self) -> None:
        import asyncio

        live_settings = replace(self.settings, groq_api_key="gsk_test_secret_never_log")

        resp_503 = MagicMock()
        resp_503.status_code = 503

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {
            "choices": [{"message": {"content": "Live Groq reply."}}],
            "usage": {"prompt_tokens": 14, "completion_tokens": 9},
        }

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[resp_503, resp_200])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("app.router.httpx.AsyncClient", return_value=mock_client):
            result = asyncio.run(call_model("Hello", "small", live_settings))

        self.assertFalse(result.mock_mode)
        self.assertEqual(result.answer, "Live Groq reply.")
        self.assertEqual(result.input_tokens, 14)
        self.assertEqual(result.output_tokens, 9)
        self.assertEqual(mock_client.post.call_count, 2)

    def test_groq_404_does_not_retry_and_sanitizes_key(self) -> None:
        import asyncio
        from app.router import RouterProviderError

        live_settings = replace(self.settings, groq_api_key="gsk_secret_should_not_appear")
        resp_404 = MagicMock()
        resp_404.status_code = 404
        resp_404.json.return_value = {
            "error": {"message": "The model `bad-model` does not exist for key gsk_secret_should_not_appear"}
        }

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=resp_404)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("app.router.httpx.AsyncClient", return_value=mock_client):
            with self.assertRaises(RouterProviderError) as ctx:
                asyncio.run(call_model("Hello", "small", live_settings))

        self.assertEqual(mock_client.post.call_count, 1)
        err_msg = str(ctx.exception)
        self.assertIn(live_settings.small_model, err_msg)
        self.assertIn("404", err_msg)
        self.assertNotIn("gsk_secret_should_not_appear", err_msg)

    def test_groq_429_strips_org_id_key_and_raw_body(self) -> None:
        import asyncio
        from app.router import RouterProviderError

        live_settings = replace(self.settings, groq_api_key="gsk_secret_should_not_appear")
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.json.return_value = {
            "error": {
                "message": "Rate limit reached in organization org_01manh9ne0e6490x9b8c63zqqa for key gsk_secret_should_not_appear"
            }
        }

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=resp_429)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("app.router.httpx.AsyncClient", return_value=mock_client), patch("app.router.asyncio.sleep", new=AsyncMock()):
            with self.assertRaises(RouterProviderError) as ctx:
                asyncio.run(call_model("Hello", "small", live_settings))

        err_msg = str(ctx.exception)
        self.assertEqual(err_msg, "Groq rate limit reached. Try again later.")
        self.assertNotIn("org_", err_msg)
        self.assertNotIn("gsk_", err_msg)

    def test_reset_demo_data_requires_confirmation(self) -> None:
        self.client.post("/api/route", json={"prompt": "What is 2 + 2?"})
        self.assertEqual(self.client.get("/api/stats").json()["total_requests"], 1)

        bad_reset = self.client.post("/api/reset", json={"confirm": False})
        self.assertEqual(bad_reset.status_code, 400)

        ok_reset = self.client.post("/api/reset", json={"confirm": True})
        self.assertEqual(ok_reset.status_code, 200)
        self.assertEqual(ok_reset.json()["deleted_logs"], 1)
        self.assertEqual(self.client.get("/api/stats").json()["total_requests"], 0)

    def test_safety_input_limits_and_rate_limit(self) -> None:
        empty_resp = self.client.post("/api/route", json={"prompt": "   "})
        self.assertEqual(empty_resp.status_code, 400)

        too_long = "x" * (self.settings.max_prompt_chars + 1)
        long_resp = self.client.post("/api/route", json={"prompt": too_long})
        self.assertEqual(long_resp.status_code, 400)

        tight_settings = replace(self.settings, rate_limit_requests=2, rate_limit_window_seconds=60)
        tight_client = TestClient(create_app(settings_override=tight_settings))
        self.assertEqual(tight_client.post("/api/route", json={"prompt": "Hi"}).status_code, 200)
        self.assertEqual(tight_client.post("/api/route", json={"prompt": "Hello"}).status_code, 200)
        self.assertEqual(tight_client.post("/api/route", json={"prompt": "Hey"}).status_code, 429)

    def test_v2_router_scoring_and_vague_clarification(self) -> None:
        s_small = score_complexity("What is the capital of France?")
        self.assertEqual(s_small.tier, "small")
        self.assertLess(s_small.score, 35)

        s_med = score_complexity("Summarize how semantic caching and model routing reduce LLM costs.")
        self.assertEqual(s_med.tier, "medium")
        self.assertGreaterEqual(s_med.score, 35)
        self.assertLess(s_med.score, 70)

        s_large = score_complexity("Debug this distributed architecture race condition and prove why the lock fails.")
        self.assertEqual(s_large.tier, "large")
        self.assertGreaterEqual(s_large.score, 70)

        clarify = self.client.post("/api/route", json={"prompt": "Fix it."})
        self.assertEqual(clarify.status_code, 200)
        cd = clarify.json()
        self.assertEqual(cd["tier"], "clarify")
        self.assertEqual(cd["model"], "local-clarify")
        self.assertEqual(cd["cost"], 0.0)
        self.assertFalse(cd["cache_hit"])

        # Sending "Fix it." again should still clarify locally, never cache-hit
        clarify2 = self.client.post("/api/route", json={"prompt": "Fix it."})
        self.assertFalse(clarify2.json()["cache_hit"])

    def test_v2_json_format_guard(self) -> None:
        self.assertEqual(
            evaluate_answer_quality("List 2 items in JSON only.", "Here is a list: 1, 2", False),
            "invalid JSON format",
        )
        self.assertIsNone(
            evaluate_answer_quality("List 2 items in JSON only.", '```json\n{"items": [1, 2]}\n```', False)
        )

    def test_v2_guard_escalation_success_and_cost_exactness(self) -> None:
        attempt1 = ModelCallResult(
            answer="Not valid json!",
            model=self.settings.small_model,
            input_tokens=20,
            output_tokens=10,
            mock_mode=True,
            truncated=False,
            max_output_tokens=300,
        )
        attempt2 = ModelCallResult(
            answer='{"items": ["LRU", "TTL"]}',
            model=self.settings.medium_model,
            input_tokens=20,
            output_tokens=15,
            mock_mode=True,
            truncated=False,
            max_output_tokens=600,
        )
        with patch("app.main.call_model", new=AsyncMock(side_effect=[attempt1, attempt2])):
            resp = self.client.post(
                "/api/route", json={"prompt": "Return 2 cache policies in JSON only."}
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["escalated"])
        self.assertEqual(data["escalated_from"], "small")
        self.assertEqual(data["escalation_reason"], "invalid JSON format")
        self.assertEqual(data["tier"], "medium")
        self.assertEqual(data["answer"], '{"items": ["LRU", "TTL"]}')

        c1 = self.settings.pricing["small"].estimate_cost(20, 10)
        c2 = self.settings.pricing["medium"].estimate_cost(20, 15)
        p1 = self.settings.premium_baseline_cost(20, 10)
        p2 = self.settings.premium_baseline_cost(20, 15)
        self.assertAlmostEqual(data["cost"], round(c1 + c2, 8), places=8)
        self.assertAlmostEqual(data["premium_baseline_cost"], round(p1 + p2, 8), places=8)
        self.assertAlmostEqual(data["money_saved"], round((p1 + p2) - (c1 + c2), 8), places=8)

        logs = self.client.get("/api/logs").json()["logs"]
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[1]["status"], "escalated")
        self.assertEqual(logs[0]["status"], "ok")

        # Final accepted answer should be cached
        hit = self.client.post("/api/route", json={"prompt": "Return 2 cache policies in JSON only."}).json()
        self.assertTrue(hit["cache_hit"])

    def test_v2_guard_escalation_failure_not_cached(self) -> None:
        bad1 = ModelCallResult(
            answer="I need more context to answer.",
            model=self.settings.small_model,
            input_tokens=15,
            output_tokens=10,
            mock_mode=True,
        )
        bad2 = ModelCallResult(
            answer="I cannot answer without more details.",
            model=self.settings.medium_model,
            input_tokens=15,
            output_tokens=10,
            mock_mode=True,
        )
        with patch("app.main.call_model", new=AsyncMock(side_effect=[bad1, bad2])):
            resp = self.client.post("/api/route", json={"prompt": "What is the capital of Mars?"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["escalated"])

        # Refusal/failed answer must NOT be cached
        good = ModelCallResult(
            answer="Mars has no official capital.",
            model=self.settings.small_model,
            input_tokens=15,
            output_tokens=8,
            mock_mode=True,
        )
        with patch("app.main.call_model", new=AsyncMock(return_value=good)):
            resp2 = self.client.post("/api/route", json={"prompt": "What is the capital of Mars?"})
        self.assertFalse(resp2.json()["cache_hit"])

    def test_benchmark_dataset_valid(self) -> None:
        from collections import Counter
        from app.config import BASE_DIR

        cases_path = BASE_DIR / "config" / "benchmark_cases.json"
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 50)
        counts = Counter(c["category"] for c in cases)
        self.assertEqual(
            dict(counts),
            {
                "easy": 15,
                "medium": 10,
                "large": 10,
                "reasoning": 5,
                "format_strict": 5,
                "paraphrase": 5,
            },
        )
        for c in cases:
            self.assertIn("id", c)
            self.assertIn("prompt", c)
            self.assertIn("expected_tier", c)
            self.assertIsInstance(c["quality_checks"], dict)

    def test_benchmark_quality_checks_and_mock_runner(self) -> None:
        from scripts.run_benchmark import check_quality, run_benchmark

        ok, errs = check_quality('{"a": 1}', {"json_valid": True, "min_length": 5})
        self.assertTrue(ok, errs)

        bad, errs = check_quality("one two three four", {"max_words": 2, "contains": ["missing"]})
        self.assertFalse(bad)
        self.assertEqual(len(errs), 2)

        json_out = Path(self.tmpdir.name) / "bench.json"
        md_out = Path(self.tmpdir.name) / "BENCH.md"
        prog_out = Path(self.tmpdir.name) / "progress.json"
        db_out = Path(self.tmpdir.name) / "bench.db"
        report = run_benchmark(
            live=False,
            json_out=json_out,
            md_out=md_out,
            progress_path=prog_out,
            routeops_db_path=db_out,
        )
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(report["total_cases"], 50)
        self.assertTrue(json_out.exists())
        self.assertTrue(md_out.exists())
        self.assertGreater(report["strategies"]["routeops"]["cache_hits"], 0)

    def test_benchmark_pacer_mock_clock_no_real_sleep(self) -> None:
        from scripts.run_benchmark import ModelPacer

        now = [100.0]
        slept: list[float] = []

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(sec: float) -> None:
            slept.append(sec)
            now[0] += sec

        pacer = ModelPacer(min_interval_s=6.5, clock=fake_clock, sleeper=fake_sleep)
        self.assertEqual(pacer.wait_if_needed("model-a"), 0.0)
        now[0] += 2.0
        # Same model after 2.0s -> must sleep 4.5s
        self.assertAlmostEqual(pacer.wait_if_needed("model-a"), 4.5, places=6)
        # Different model immediately -> 0.0s
        self.assertEqual(pacer.wait_if_needed("model-b"), 0.0)
        # Same model after >= 6.5s -> 0.0s
        now[0] += 7.0
        self.assertEqual(pacer.wait_if_needed("model-a"), 0.0)
        self.assertEqual(len(slept), 1)

    def test_benchmark_partial_metrics_and_resume(self) -> None:
        from scripts.run_benchmark import finalize_strategy_metrics, run_benchmark

        partial = finalize_strategy_metrics(
            records=[
                {
                    "id": "bm-01",
                    "category": "easy",
                    "tier": "small",
                    "cache_hit": False,
                    "escalated": False,
                    "truncated": False,
                    "latency_ms": 100.0,
                    "cost": 0.0001,
                    "premium_baseline_cost": 0.0010,
                    "quality_passed": True,
                    "quality_failures": [],
                },
                {
                    "id": "bm-02",
                    "category": "easy",
                    "tier": "small",
                    "cache_hit": False,
                    "escalated": False,
                    "truncated": False,
                    "latency_ms": 200.0,
                    "cost": 0.0001,
                    "premium_baseline_cost": 0.0010,
                    "quality_passed": False,
                    "quality_failures": ["min_length"],
                },
            ],
            total_cases=50,
            error="HTTP 429",
        )
        self.assertEqual(partial["completed_cases"], 2)
        self.assertEqual(partial["quality_pass_percent"], 50.0)
        self.assertEqual(partial["cost_saved_vs_premium_percent"], 90.0)
        self.assertEqual(partial["error"], "HTTP 429")

        # Verify --resume skips already completed cases
        mini_cases = Path(self.tmpdir.name) / "mini_cases.json"
        mini_cases.write_text(
            json.dumps(
                [
                    {"id": "m-1", "category": "easy", "prompt": "What is 1+1?", "expected_tier": "small", "quality_checks": {"min_length": 1}},
                    {"id": "m-2", "category": "easy", "prompt": "What is 2+2?", "expected_tier": "small", "quality_checks": {"min_length": 1}},
                ]
            ),
            encoding="utf-8",
        )
        prog = Path(self.tmpdir.name) / "prog.json"
        prog.write_text(
            json.dumps(
                {
                    "mode": "mock",
                    "strategies": {
                        "all_small": [
                            {
                                "id": "m-1", "category": "easy", "tier": "small", "model": "mock",
                                "cache_hit": False, "escalated": False, "truncated": False,
                                "latency_ms": 10.0, "cost": 0.0001, "premium_baseline_cost": 0.0005,
                                "quality_passed": True, "quality_failures": [],
                            }
                        ],
                        "all_large": [],
                        "routeops": [],
                    }
                }
            ),
            encoding="utf-8",
        )
        report = run_benchmark(
            live=False,
            resume=True,
            cases_path=mini_cases,
            json_out=Path(self.tmpdir.name) / "r.json",
            md_out=Path(self.tmpdir.name) / "r.md",
            progress_path=prog,
            routeops_db_path=Path(self.tmpdir.name) / "rdb.db",
        )
        self.assertEqual(report["strategies"]["all_small"]["completed_cases"], 2)
        self.assertGreater(report["strategies"]["all_small"]["cost_saved_vs_premium_percent"], 0.0)

    def test_api_key_auth_401_wrong_correct_unset(self) -> None:
        # Unset -> open local demo
        self.assertFalse(self.client.get("/health").json()["auth_required"])
        self.assertEqual(self.client.get("/api/stats").status_code, 200)

        # Set -> /health public, /api/* requires X-API-Key
        authed_settings = replace(self.settings, routeops_api_key="routeops_secret_123")
        authed_client = TestClient(create_app(settings_override=authed_settings))

        h = authed_client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["auth_required"])
        self.assertNotIn("routeops_secret_123", h.text)

        self.assertEqual(authed_client.get("/api/stats").status_code, 401)
        self.assertEqual(authed_client.post("/api/route", json={"prompt": "Hi"}).status_code, 401)
        self.assertEqual(
            authed_client.get("/api/stats", headers={"X-API-Key": "wrong_key"}).status_code,
            401,
        )
        self.assertEqual(
            authed_client.get("/api/stats", headers={"X-API-Key": "routeops_secret_123"}).status_code,
            200,
        )

    def test_request_id_and_structured_json_log(self) -> None:
        import uuid

        with self.assertLogs("routeops.access", level="INFO") as cm:
            resp = self.client.post("/api/route", json={"prompt": "What is the capital of France?"})

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        req_id = data["request_id"]
        uuid.UUID(req_id)  # valid UUID
        self.assertEqual(resp.headers.get("X-Request-ID"), req_id)

        logs = self.client.get("/api/logs").json()["logs"]
        self.assertEqual(logs[0]["request_id"], req_id)

        log_payload = json.loads(cm.output[-1].split(":", 2)[-1])
        self.assertEqual(log_payload["request_id"], req_id)
        self.assertEqual(log_payload["tier"], "small")
        self.assertNotIn("prompt", log_payload)
        self.assertNotIn("France", cm.output[-1])

    def test_conflicting_constraints_route_to_clarify(self) -> None:
        for p in (
            "Prove P != NP in exactly 1 word.",
            "Explain distributed consensus architecture in detail, in at most 3 words.",
            "Write a comprehensive step-by-step system design in one word.",
        ):
            r = self.client.post("/api/route", json={"prompt": p})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["tier"], "clarify")
            self.assertEqual(r.json()["cost"], 0.0)


if __name__ == "__main__":
    unittest.main()
