"""SQLite persistence for request logs, stats, and semantic cache."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    """Create database tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT,
                created_at TEXT NOT NULL,
                prompt TEXT NOT NULL,
                tier TEXT NOT NULL,
                model TEXT NOT NULL,
                cache_hit INTEGER NOT NULL,
                similarity REAL,
                latency_ms REAL NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost REAL NOT NULL DEFAULT 0.0,
                large_model_cost REAL NOT NULL DEFAULT 0.0,
                money_saved REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                error_message TEXT
            )
            """
        )
        log_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(request_logs)").fetchall()
        }
        if "request_id" not in log_cols:
            conn.execute("ALTER TABLE request_logs ADD COLUMN request_id TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                embedding_version TEXT NOT NULL DEFAULT 'lexical-v1',
                embedding_json TEXT NOT NULL,
                answer TEXT NOT NULL,
                source_tier TEXT NOT NULL,
                source_model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(semantic_cache)").fetchall()
        }
        if "embedding_version" not in cols:
            conn.execute(
                "ALTER TABLE semantic_cache ADD COLUMN embedding_version TEXT NOT NULL DEFAULT 'lexical-v1'"
            )
        conn.commit()


def log_request(
    db_path: Path,
    *,
    request_id: str | None = None,
    prompt: str,
    tier: str,
    model: str,
    cache_hit: bool,
    similarity: float | None,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    estimated_cost: float,
    large_model_cost: float,
    money_saved: float,
    status: str = "ok",
    error_message: str | None = None,
) -> int:
    """Insert a request log record and return its row ID."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO request_logs (
                request_id, created_at, prompt, tier, model, cache_hit, similarity,
                latency_ms, input_tokens, output_tokens, estimated_cost,
                large_model_cost, money_saved, status, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                created_at,
                prompt,
                tier,
                model,
                1 if cache_hit else 0,
                round(similarity, 4) if similarity is not None else None,
                round(latency_ms, 2),
                int(input_tokens),
                int(output_tokens),
                round(estimated_cost, 8),
                round(large_model_cost, 8),
                round(money_saved, 8),
                status,
                error_message,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_recent_logs(db_path: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Fetch recent request logs ordered newest-first."""
    safe_limit = max(1, min(limit, 200))
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, request_id, created_at, prompt, tier, model, cache_hit, similarity,
                   latency_ms, input_tokens, output_tokens, estimated_cost,
                   large_model_cost, money_saved, status, error_message
            FROM request_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["cache_hit"] = bool(item["cache_hit"])
        result.append(item)
    return result


def get_stats(db_path: Path) -> dict[str, Any]:
    """Aggregate LLMOps metrics from request_logs."""
    with _connect(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                COALESCE(SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END), 0) AS cache_hits,
                COALESCE(SUM(estimated_cost), 0.0) AS total_cost,
                COALESCE(SUM(large_model_cost), 0.0) AS always_large_cost,
                COALESCE(SUM(money_saved), 0.0) AS money_saved,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
            FROM request_logs
            """
        ).fetchone()

        tier_rows = conn.execute(
            """
            SELECT tier, COUNT(*) AS cnt
            FROM request_logs
            GROUP BY tier
            """
        ).fetchall()

        latency_rows = conn.execute(
            "SELECT latency_ms FROM request_logs"
        ).fetchall()

    latencies = [float(r["latency_ms"]) for r in latency_rows]
    median_latency_ms = round(statistics.median(latencies), 2) if latencies else 0.0

    requests_per_tier = {"cached": 0, "small": 0, "medium": 0, "large": 0}
    for row in tier_rows:
        t = row["tier"]
        if t in requests_per_tier:
            requests_per_tier[t] = int(row["cnt"])
        else:
            requests_per_tier[t] = int(row["cnt"])

    total = int(agg["total_requests"])
    hits = int(agg["cache_hits"])
    hit_rate = round((hits / total), 4) if total > 0 else 0.0
    total_cost = round(float(agg["total_cost"]), 8)
    premium_baseline_cost = round(float(agg["always_large_cost"]), 8)
    money_saved = round(premium_baseline_cost - total_cost, 8)

    return {
        "total_requests": total,
        "cache_hits": hits,
        "cache_hit_rate": hit_rate,
        "total_cost": total_cost,
        "premium_baseline_cost": premium_baseline_cost,
        "money_saved": money_saved,
        "avg_latency_ms": round(float(agg["avg_latency_ms"]), 2),
        "median_latency_ms": median_latency_ms,
        "requests_per_tier": requests_per_tier,
    }


def reset_demo_data(db_path: Path) -> dict[str, int]:
    """Clear request logs and semantic cache entries without touching .env files."""
    with _connect(db_path) as conn:
        logs_deleted = conn.execute("DELETE FROM request_logs").rowcount
        cache_deleted = conn.execute("DELETE FROM semantic_cache").rowcount
        conn.commit()
    return {
        "deleted_logs": int(logs_deleted or 0),
        "deleted_cache": int(cache_deleted or 0),
    }
