"""Local semantic embeddings with lazy loading and lexical fallback.

Primary: fastembed with BAAI/bge-small-en-v1.5 (lazy-loaded on first use).
Secondary: sentence-transformers with all-MiniLM-L6-v2 (if fastembed fails).
Fallback: deterministic 384-dim feature-hashed lexical embeddings (lexical_fallback).
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from dataclasses import dataclass
from typing import Any, Sequence

PRIMARY_MODEL = "BAAI/bge-small-en-v1.5"
SECONDARY_MODEL = "all-MiniLM-L6-v2"
LEXICAL_MODEL = "lexical-hash-384d"
LEXICAL_VERSION = "lexical-v1"
LEXICAL_DIM = 384

FILLER_WORDS = frozenset(
    {
        "a", "an", "and", "are", "can", "could", "do", "for", "hello", "hey",
        "hi", "how", "i", "in", "is", "it", "me", "of", "on", "please",
        "tell", "that", "the", "this", "to", "what", "whats", "would", "you", "your",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_lock = threading.Lock()
_state: dict[str, Any] = {
    "initialized": False,
    "backend": None,
    "model_obj": None,
    "cache_mode": "semantic_embedding",
    "embedding_model": PRIMARY_MODEL,
    "embedding_version": PRIMARY_MODEL,
    "fallback_reason": None,
}


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding vector and metadata about which backend produced it."""

    vector: list[float]
    cache_mode: str
    embedding_model: str
    embedding_version: str


def _hash_feature(feature: str) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw_int = int.from_bytes(digest, "little")
    bucket = raw_int % LEXICAL_DIM
    sign = 1.0 if ((raw_int >> 16) & 1) == 0 else -1.0
    return bucket, sign


def _add_feature(vec: list[float], feature: str, weight: float) -> None:
    bucket, sign = _hash_feature(feature)
    vec[bucket] += sign * weight


def _lexical_embed_text(text: str) -> list[float]:
    normalized = text.lower().replace("what's", "whats").replace("'", "")
    tokens = _TOKEN_RE.findall(normalized)
    vec = [0.0] * LEXICAL_DIM
    if not tokens:
        return vec

    content_tokens: list[str] = []
    for tok in tokens:
        if tok in FILLER_WORDS:
            _add_feature(vec, f"f:{tok}", 0.12)
        else:
            content_tokens.append(tok)
            _add_feature(vec, f"w:{tok}", 1.0)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    _add_feature(vec, f"c3:{tok[i:i + 3]}", 0.35)

    for i in range(len(content_tokens) - 1):
        _add_feature(vec, f"b:{content_tokens[i]}_{content_tokens[i + 1]}", 0.55)

    norm = math.sqrt(sum(v * v for v in vec))
    return vec if norm == 0.0 else [v / norm for v in vec]


def _normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(v) / norm for v in vec]


def _ensure_loaded() -> None:
    if _state["initialized"]:
        return
    with _lock:
        if _state["initialized"]:
            return
        try:
            from fastembed import TextEmbedding  # type: ignore

            model = TextEmbedding(model_name=PRIMARY_MODEL)
            _state.update(
                {
                    "initialized": True,
                    "backend": "fastembed",
                    "model_obj": model,
                    "cache_mode": "semantic_embedding",
                    "embedding_model": PRIMARY_MODEL,
                    "embedding_version": PRIMARY_MODEL,
                    "fallback_reason": None,
                }
            )
            return
        except Exception as fastembed_err:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                model = SentenceTransformer(SECONDARY_MODEL)
                _state.update(
                    {
                        "initialized": True,
                        "backend": "sentence_transformers",
                        "model_obj": model,
                        "cache_mode": "semantic_embedding",
                        "embedding_model": SECONDARY_MODEL,
                        "embedding_version": SECONDARY_MODEL,
                        "fallback_reason": None,
                    }
                )
                return
            except Exception as st_err:
                _state.update(
                    {
                        "initialized": True,
                        "backend": "lexical",
                        "model_obj": None,
                        "cache_mode": "lexical_fallback",
                        "embedding_model": LEXICAL_MODEL,
                        "embedding_version": LEXICAL_VERSION,
                        "fallback_reason": f"fastembed={type(fastembed_err).__name__}, st={type(st_err).__name__}",
                    }
                )


def reset_embedder_for_tests() -> None:
    """Reset lazy loader state (used by unit tests)."""
    with _lock:
        _state.update(
            {
                "initialized": False,
                "backend": None,
                "model_obj": None,
                "cache_mode": "semantic_embedding",
                "embedding_model": PRIMARY_MODEL,
                "embedding_version": PRIMARY_MODEL,
                "fallback_reason": None,
            }
        )


def get_embedding_status() -> dict[str, Any]:
    """Return current embedding backend status without forcing heavy model load if not yet loaded."""
    return {
        "initialized": bool(_state["initialized"]),
        "cache_mode": _state["cache_mode"],
        "embedding_model": _state["embedding_model"],
        "embedding_version": _state["embedding_version"],
        "fallback_reason": _state["fallback_reason"],
    }


def embed_with_metadata(text: str) -> EmbeddingResult:
    """Compute an L2-normalized embedding vector along with active backend metadata."""
    _ensure_loaded()
    backend = _state["backend"]
    model_obj = _state["model_obj"]

    if backend == "fastembed" and model_obj is not None:
        raw_vec = next(iter(model_obj.embed([text])))
        vec = _normalize(raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec))
    elif backend == "sentence_transformers" and model_obj is not None:
        raw_vec = model_obj.encode([text], normalize_embeddings=True)[0]
        vec = _normalize(raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec))
    else:
        vec = _lexical_embed_text(text)

    return EmbeddingResult(
        vector=vec,
        cache_mode=_state["cache_mode"],
        embedding_model=_state["embedding_model"],
        embedding_version=_state["embedding_version"],
    )


def embed_text(text: str) -> list[float]:
    """Compute an L2-normalized local embedding vector for the given text."""
    return embed_with_metadata(text).vector


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
