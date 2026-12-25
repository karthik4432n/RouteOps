"""FastAPI application for RouteOps v1."""

from __future__ import annotations

import json
import logging
import secrets
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.cache import SemanticCache
from app.config import BASE_DIR, Settings, load_settings
from app.db import get_recent_logs, get_stats, init_db, log_request, reset_demo_data
from app.embeddings import get_embedding_status
from app.evals import load_eval_cases, run_evals
from app.router import (
    RouterProviderError,
    call_model,
    evaluate_answer_quality,
    next_tier,
    score_complexity,
)

STATIC_DIR = BASE_DIR / "static"
ACCESS_LOGGER = logging.getLogger("routeops.access")
if not ACCESS_LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    ACCESS_LOGGER.addHandler(_handler)
    ACCESS_LOGGER.setLevel(logging.INFO)


def _emit_route_log(
    *,
    request_id: str,
    tier: str,
    model: str,
    cache_hit: bool,
    latency_ms: float,
    cost: float,
    escalated: bool,
) -> None:
    """Emit structured JSON log line without prompt text or secrets."""
    ACCESS_LOGGER.info(
        json.dumps(
            {
                "event": "route_request",
                "request_id": request_id,
                "tier": tier,
                "model": model,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
                "cost": cost,
                "escalated": escalated,
            }
        )
    )


class RouteRequest(BaseModel):
    """Request body for POST /api/route."""

    prompt: str = Field(..., description="User prompt to cache-check and route.")


class ResetRequest(BaseModel):
    """Request body for POST /api/reset."""

    confirm: bool = Field(default=False, description="Must be true to clear demo logs and cache.")


class SlidingWindowRateLimiter:
    """Simple in-memory per-client sliding window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        if len(self._hits) > 1024:
            stale = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
            for k in stale:
                del self._hits[k]
        bucket = self._hits[client_key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = settings_override or load_settings()
    init_db(settings.db_path)

    cache = SemanticCache(
        db_path=settings.db_path,
        similarity_threshold=settings.cache_similarity_threshold,
        ttl_seconds=settings.cache_ttl_seconds,
    )
    limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )

    application = FastAPI(
        title="RouteOps v1",
        description="Semantic caching, cost-aware model routing, LLMOps logging, and agent evals.",
        version="1.0.0",
    )
    application.state.settings = settings
    application.state.cache = cache
    application.state.limiter = limiter

    async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = settings.routeops_api_key
        if not expected:
            return
        if not x_api_key or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key header.",
            )

    @application.get("/", include_in_schema=False)
    async def serve_dashboard() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard not found.")
        return FileResponse(index_path)

    @application.get("/health")
    async def health() -> dict:
        emb_status = get_embedding_status()
        return {
            "status": "ok",
            "mode": "mock" if settings.mock_mode else "groq",
            "auth_required": bool(settings.routeops_api_key),
            "models": {
                "small": settings.small_model,
                "medium": settings.medium_model,
                "large": settings.large_model,
            },
            "cache_threshold": settings.cache_similarity_threshold,
            "cache_ttl_seconds": settings.cache_ttl_seconds,
            "cache_mode": emb_status["cache_mode"],
            "embedding_model": emb_status["embedding_model"],
            "embedding_version": emb_status["embedding_version"],
            "embedding_initialized": emb_status["initialized"],
            "eval_cases_count": len(load_eval_cases(settings.eval_cases_path)),
        }

    @application.post("/api/route", dependencies=[Depends(require_api_key)])
    async def route_prompt(payload: RouteRequest, request: Request) -> JSONResponse:
        client_ip = request.client.host if request.client else "local"
        if not limiter.allow(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait a moment before sending another prompt.",
            )

        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
        if len(prompt) > settings.max_prompt_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt exceeds maximum length of {settings.max_prompt_chars} characters.",
            )

        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        assessment = score_complexity(prompt)
        emb_status = get_embedding_status()

        if assessment.action == "clarify":
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            clarify_answer = (
                "Your constraints conflict (deep/detailed task vs extreme brevity). Which constraint should I drop?"
                if "conflicting constraints" in assessment.reason
                else "Could you share a bit more context—what code, error message, or goal would you like help with?"
            )
            log_request(
                settings.db_path,
                request_id=request_id,
                prompt=prompt,
                tier="clarify",
                model="local-clarify",
                cache_hit=False,
                similarity=None,
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
                estimated_cost=0.0,
                large_model_cost=0.0,
                money_saved=0.0,
                status="clarify",
            )
            _emit_route_log(
                request_id=request_id,
                tier="clarify",
                model="local-clarify",
                cache_hit=False,
                latency_ms=latency_ms,
                cost=0.0,
                escalated=False,
            )
            return JSONResponse(
                {
                    "request_id": request_id,
                    "answer": clarify_answer,
                    "tier": "clarify",
                    "model": "local-clarify",
                    "cache_hit": False,
                    "cache_mode": emb_status["cache_mode"],
                    "embedding_version": emb_status["embedding_version"],
                    "similarity": None,
                    "latency_ms": latency_ms,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost": 0.0,
                    "premium_baseline_cost": 0.0,
                    "money_saved": 0.0,
                    "cost_is_estimate": True,
                    "truncated": False,
                    "escalated": False,
                    "escalated_from": None,
                    "escalation_reason": None,
                    "routing_score": assessment.score,
                    "routing_confidence": assessment.confidence,
                    "routing_features": assessment.features,
                    "mock_mode": settings.mock_mode,
                    "routing_reason": assessment.reason,
                },
                headers={"X-Request-ID": request_id},
            )

        hit = cache.lookup(prompt)
        if hit is not None:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            premium_cost = settings.premium_baseline_cost(hit.input_tokens, hit.output_tokens)
            saved = round(premium_cost - 0.0, 8)
            log_request(
                settings.db_path,
                request_id=request_id,
                prompt=prompt,
                tier="cached",
                model="cached",
                cache_hit=True,
                similarity=hit.similarity,
                latency_ms=latency_ms,
                input_tokens=hit.input_tokens,
                output_tokens=hit.output_tokens,
                estimated_cost=0.0,
                large_model_cost=premium_cost,
                money_saved=saved,
                status="ok",
            )
            _emit_route_log(
                request_id=request_id,
                tier="cached",
                model="cached",
                cache_hit=True,
                latency_ms=latency_ms,
                cost=0.0,
                escalated=False,
            )
            return JSONResponse(
                {
                    "request_id": request_id,
                    "answer": hit.answer,
                    "tier": "cached",
                    "model": "cached",
                    "cache_hit": True,
                    "cache_mode": hit.cache_mode,
                    "embedding_version": hit.embedding_version,
                    "similarity": hit.similarity,
                    "latency_ms": latency_ms,
                    "input_tokens": hit.input_tokens,
                    "output_tokens": hit.output_tokens,
                    "cost": 0.0,
                    "premium_baseline_cost": premium_cost,
                    "money_saved": saved,
                    "cost_is_estimate": True,
                    "truncated": False,
                    "escalated": False,
                    "escalated_from": None,
                    "escalation_reason": None,
                    "routing_score": None,
                    "routing_confidence": 1.0,
                    "routing_features": ["semantic cache hit"],
                    "mock_mode": settings.mock_mode,
                    "routing_reason": f"Semantic cache hit (similarity {hit.similarity:.2f} >= {settings.cache_similarity_threshold:.2f})",
                },
                headers={"X-Request-ID": request_id},
            )

        tier = assessment.tier
        try:
            result = await call_model(prompt, tier, settings)
        except RouterProviderError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            log_request(
                settings.db_path,
                request_id=request_id,
                prompt=prompt,
                tier=tier,
                model=getattr(settings, f"{tier}_model"),
                cache_hit=False,
                similarity=None,
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
                estimated_cost=0.0,
                large_model_cost=0.0,
                money_saved=0.0,
                status="error",
                error_message=str(exc),
            )
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        cost1 = settings.pricing[tier].estimate_cost(result.input_tokens, result.output_tokens)
        prem1 = settings.premium_baseline_cost(result.input_tokens, result.output_tokens)
        guard_reason = evaluate_answer_quality(prompt, result.answer, result.truncated)

        escalated_to = next_tier(tier) if guard_reason else None
        if guard_reason and escalated_to is not None:
            attempt1_ms = round((time.perf_counter() - start) * 1000.0, 2)
            log_request(
                settings.db_path,
                request_id=request_id,
                prompt=prompt,
                tier=tier,
                model=result.model,
                cache_hit=False,
                similarity=None,
                latency_ms=attempt1_ms,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                estimated_cost=cost1,
                large_model_cost=prem1,
                money_saved=round(prem1 - cost1, 8),
                status="escalated",
                error_message=guard_reason,
            )

            try:
                result2 = await call_model(prompt, escalated_to, settings)
            except RouterProviderError as exc:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                log_request(
                    settings.db_path,
                    prompt=prompt,
                    tier=escalated_to,
                    model=getattr(settings, f"{escalated_to}_model"),
                    cache_hit=False,
                    similarity=None,
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost=0.0,
                    large_model_cost=0.0,
                    money_saved=0.0,
                    status="error",
                    error_message=str(exc),
                )
                raise HTTPException(status_code=502, detail=str(exc)) from exc

            cost2 = settings.pricing[escalated_to].estimate_cost(result2.input_tokens, result2.output_tokens)
            prem2 = settings.premium_baseline_cost(result2.input_tokens, result2.output_tokens)
            guard_reason_2 = evaluate_answer_quality(prompt, result2.answer, result2.truncated)
            attempt2_ms = round((time.perf_counter() - start) * 1000.0 - attempt1_ms, 2)
            attempt2_ms = max(0.01, attempt2_ms)

            log_request(
                settings.db_path,
                request_id=request_id,
                prompt=prompt,
                tier=escalated_to,
                model=result2.model,
                cache_hit=False,
                similarity=None,
                latency_ms=attempt2_ms,
                input_tokens=result2.input_tokens,
                output_tokens=result2.output_tokens,
                estimated_cost=cost2,
                large_model_cost=prem2,
                money_saved=round(prem2 - cost2, 8),
                status="ok" if guard_reason_2 is None else "guard_failed",
                error_message=guard_reason_2,
            )

            if guard_reason_2 is None:
                cache.store(
                    prompt=prompt,
                    answer=result2.answer,
                    source_tier=escalated_to,
                    source_model=result2.model,
                    input_tokens=result2.input_tokens,
                    output_tokens=result2.output_tokens,
                )

            total_latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            total_cost = round(cost1 + cost2, 8)
            total_prem = round(prem1 + prem2, 8)
            total_saved = round(total_prem - total_cost, 8)
            emb_status = get_embedding_status()

            _emit_route_log(
                request_id=request_id,
                tier=escalated_to,
                model=result2.model,
                cache_hit=False,
                latency_ms=total_latency_ms,
                cost=total_cost,
                escalated=True,
            )

            return JSONResponse(
                {
                    "request_id": request_id,
                    "answer": result2.answer,
                    "tier": escalated_to,
                    "model": result2.model,
                    "cache_hit": False,
                    "cache_mode": emb_status["cache_mode"],
                    "embedding_version": emb_status["embedding_version"],
                    "similarity": None,
                    "latency_ms": total_latency_ms,
                    "input_tokens": result.input_tokens + result2.input_tokens,
                    "output_tokens": result.output_tokens + result2.output_tokens,
                    "cost": total_cost,
                    "premium_baseline_cost": total_prem,
                    "money_saved": total_saved,
                    "cost_is_estimate": True,
                    "truncated": result2.truncated,
                    "max_output_tokens": result2.max_output_tokens,
                    "escalated": True,
                    "escalated_from": tier,
                    "escalation_reason": guard_reason,
                    "routing_score": assessment.score,
                    "routing_confidence": assessment.confidence,
                    "routing_features": assessment.features,
                    "mock_mode": result2.mock_mode,
                    "routing_reason": f"{assessment.reason} -> escalated {tier} -> {escalated_to} ({guard_reason})",
                },
                headers={"X-Request-ID": request_id},
            )

        if guard_reason is None:
            cache.store(
                prompt=prompt,
                answer=result.answer,
                source_tier=tier,
                source_model=result.model,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        saved = round(prem1 - cost1, 8)

        log_request(
            settings.db_path,
            request_id=request_id,
            prompt=prompt,
            tier=tier,
            model=result.model,
            cache_hit=False,
            similarity=None,
            latency_ms=latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            estimated_cost=cost1,
            large_model_cost=prem1,
            money_saved=saved,
            status="ok" if guard_reason is None else "guard_failed",
            error_message=guard_reason,
        )

        _emit_route_log(
            request_id=request_id,
            tier=tier,
            model=result.model,
            cache_hit=False,
            latency_ms=latency_ms,
            cost=cost1,
            escalated=False,
        )

        emb_status = get_embedding_status()
        return JSONResponse(
            {
                "request_id": request_id,
                "answer": result.answer,
                "tier": tier,
                "model": result.model,
                "cache_hit": False,
                "cache_mode": emb_status["cache_mode"],
                "embedding_version": emb_status["embedding_version"],
                "similarity": None,
                "latency_ms": latency_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost": cost1,
                "premium_baseline_cost": prem1,
                "money_saved": saved,
                "cost_is_estimate": True,
                "truncated": result.truncated,
                "max_output_tokens": result.max_output_tokens,
                "escalated": False,
                "escalated_from": None,
                "escalation_reason": guard_reason,
                "routing_score": assessment.score,
                "routing_confidence": assessment.confidence,
                "routing_features": assessment.features,
                "mock_mode": result.mock_mode,
                "routing_reason": assessment.reason,
            },
            headers={"X-Request-ID": request_id},
        )

    @application.get("/api/stats", dependencies=[Depends(require_api_key)])
    async def stats() -> dict:
        data = get_stats(settings.db_path)
        emb_status = get_embedding_status()
        data["mode"] = "mock" if settings.mock_mode else "groq"
        data["cache_mode"] = emb_status["cache_mode"]
        data["embedding_model"] = emb_status["embedding_model"]
        data["cost_is_estimate"] = True
        return data

    @application.get("/api/logs", dependencies=[Depends(require_api_key)])
    async def logs(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        return {"logs": get_recent_logs(settings.db_path, limit=limit)}

    @application.post("/api/evals/run", dependencies=[Depends(require_api_key)])
    async def evals_run() -> dict:
        return run_evals(settings)

    @application.post("/api/reset", dependencies=[Depends(require_api_key)])
    async def reset_demo(payload: ResetRequest) -> dict:
        if not payload.confirm:
            raise HTTPException(
                status_code=400,
                detail="Confirmation required: send {\"confirm\": true} to reset demo logs and cache.",
            )
        counts = reset_demo_data(settings.db_path)
        return {"status": "reset", **counts}

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return application


app = create_app()
