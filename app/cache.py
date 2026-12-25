"""SQLite-backed versioned semantic cache with cosine similarity, TTL, and guardrails."""

from __future__ import annotations

from contextlib import contextmanager
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from app.embeddings import cosine_similarity, embed_with_metadata

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|cant|don't|dont|doesn't|doesnt|didn't|didnt|won't|wont|shouldn't|shouldnt|couldn't|couldnt|without|disable|disabled)\b",
    re.IGNORECASE,
)


def _extract_numbers(text: str) -> list[str]:
    return _NUMBER_RE.findall(text)


def _has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


@dataclass(frozen=True)
class CacheLookupResult:
    """Result returned on a semantic cache hit."""

    prompt: str
    answer: str
    similarity: float
    source_tier: str
    source_model: str
    input_tokens: int
    output_tokens: int
    cache_mode: str
    embedding_version: str


class SemanticCache:
    """Local versioned semantic cache using vector embeddings, cosine similarity, and guards."""

    def __init__(
        self,
        db_path: Path,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
    ) -> None:
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def lookup(self, prompt: str) -> CacheLookupResult | None:
        """Find the closest non-expired, version-matched cached prompt above threshold."""
        emb = embed_with_metadata(prompt)
        now = time.time()

        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache WHERE expires_at <= ?", (now,))
            conn.commit()
            rows = conn.execute(
                """
                SELECT prompt, embedding_version, embedding_json, answer,
                       source_tier, source_model, input_tokens, output_tokens
                FROM semantic_cache
                WHERE expires_at > ? AND embedding_version = ?
                """,
                (now, emb.embedding_version),
            ).fetchall()

        query_numbers = _extract_numbers(prompt)
        query_neg = _has_negation(prompt)

        best_row = None
        best_sim = -1.0
        for row in rows:
            cached_prompt = row["prompt"]
            if _extract_numbers(cached_prompt) != query_numbers:
                continue
            if _has_negation(cached_prompt) != query_neg:
                continue

            cached_vec = json.loads(row["embedding_json"])
            sim = cosine_similarity(emb.vector, cached_vec)
            if sim > best_sim:
                best_sim = sim
                best_row = row

        if best_row is not None and best_sim >= self.similarity_threshold:
            return CacheLookupResult(
                prompt=best_row["prompt"],
                answer=best_row["answer"],
                similarity=round(best_sim, 4),
                source_tier=best_row["source_tier"],
                source_model=best_row["source_model"],
                input_tokens=int(best_row["input_tokens"]),
                output_tokens=int(best_row["output_tokens"]),
                cache_mode=emb.cache_mode,
                embedding_version=emb.embedding_version,
            )
        return None

    def store(
        self,
        *,
        prompt: str,
        answer: str,
        source_tier: str,
        source_model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        """Store a prompt, its versioned embedding, and its model answer with TTL."""
        emb = embed_with_metadata(prompt)
        now = time.time()
        expires_at = now + max(1, self.ttl_seconds)

        with self._connect() as conn:
            conn.execute(
                "DELETE FROM semantic_cache WHERE prompt = ? AND embedding_version = ?",
                (prompt, emb.embedding_version),
            )
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    prompt, embedding_version, embedding_json, answer, source_tier,
                    source_model, input_tokens, output_tokens, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt,
                    emb.embedding_version,
                    json.dumps(emb.vector),
                    answer,
                    source_tier,
                    source_model,
                    int(input_tokens),
                    int(output_tokens),
                    now,
                    expires_at,
                ),
            )
            conn.commit()
