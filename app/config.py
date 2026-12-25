"""Configuration loader for RouteOps v1.

Loads non-secret defaults from config/.env.example and overrides from .env / environment.
GROQ_API_KEY is read strictly from the environment (or local .env, never hardcoded).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_EXAMPLE_PATH = BASE_DIR / "config" / ".env.example"
ENV_PATH = BASE_DIR / ".env"
CONFIG_ENV_PATH = BASE_DIR / "config" / ".env"


def _load_env_files() -> dict[str, str]:
    """Load default values from config/.env.example and apply local .env overrides."""
    defaults: dict[str, str] = {}
    if ENV_EXAMPLE_PATH.exists():
        raw_defaults = dotenv_values(ENV_EXAMPLE_PATH)
        for k, v in raw_defaults.items():
            if k not in ("GROQ_API_KEY", "ROUTEOPS_API_KEY") and v is not None:
                defaults[k] = v

    if CONFIG_ENV_PATH.exists():
        load_dotenv(CONFIG_ENV_PATH, override=False)
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    return defaults


def _get_str(key: str, defaults: dict[str, str], fallback: str = "") -> str:
    val = os.getenv(key)
    if val is not None and val != "":
        return val
    return defaults.get(key, fallback)


def _get_float(key: str, defaults: dict[str, str], fallback: float) -> float:
    raw = _get_str(key, defaults, str(fallback))
    try:
        return float(raw)
    except ValueError:
        return fallback


def _get_int(key: str, defaults: dict[str, str], fallback: int) -> int:
    raw = _get_str(key, defaults, str(fallback))
    try:
        return int(raw)
    except ValueError:
        return fallback


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing for a model tier."""

    input_per_1m: float
    output_per_1m: float

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate estimated USD cost for the given token counts."""
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.input_per_1m
        out_cost = (max(0, output_tokens) / 1_000_000.0) * self.output_per_1m
        return round(in_cost + out_cost, 8)


@dataclass(frozen=True)
class Settings:
    """Application settings."""

    groq_api_key: str
    routeops_api_key: str
    small_model: str
    medium_model: str
    large_model: str
    pricing: dict[str, ModelPricing]
    max_output_tokens: dict[str, int]
    cache_similarity_threshold: float
    cache_ttl_seconds: int
    max_prompt_chars: int
    rate_limit_requests: int
    rate_limit_window_seconds: int
    db_path: Path
    eval_cases_path: Path

    @property
    def mock_mode(self) -> bool:
        """Return True when no GROQ_API_KEY is configured."""
        return not bool(self.groq_api_key.strip())

    def premium_baseline_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Return the highest estimated cost among configured model tiers."""
        return max(
            tier_pricing.estimate_cost(input_tokens, output_tokens)
            for tier_pricing in self.pricing.values()
        )


def load_settings(db_path_override: Path | str | None = None) -> Settings:
    """Build a Settings object from environment variables and config/.env.example."""
    defaults = _load_env_files()

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    routeops_api_key = os.getenv("ROUTEOPS_API_KEY", "").strip()

    small_model = _get_str("SMALL_MODEL", defaults, "openai/gpt-oss-20b")
    medium_model = _get_str("MEDIUM_MODEL", defaults, "openai/gpt-oss-20b")
    large_model = _get_str("LARGE_MODEL", defaults, "openai/gpt-oss-120b")

    pricing = {
        "small": ModelPricing(
            input_per_1m=_get_float("SMALL_INPUT_PRICE_PER_1M", defaults, 0.17),
            output_per_1m=_get_float("SMALL_OUTPUT_PRICE_PER_1M", defaults, 0.36),
        ),
        "medium": ModelPricing(
            input_per_1m=_get_float("MEDIUM_INPUT_PRICE_PER_1M", defaults, 0.17),
            output_per_1m=_get_float("MEDIUM_OUTPUT_PRICE_PER_1M", defaults, 0.36),
        ),
        "large": ModelPricing(
            input_per_1m=_get_float("LARGE_INPUT_PRICE_PER_1M", defaults, 0.33),
            output_per_1m=_get_float("LARGE_OUTPUT_PRICE_PER_1M", defaults, 0.71),
        ),
    }

    max_output_tokens = {
        "small": _get_int("SMALL_MAX_OUTPUT_TOKENS", defaults, 500),
        "medium": _get_int("MEDIUM_MAX_OUTPUT_TOKENS", defaults, 900),
        "large": _get_int("LARGE_MAX_OUTPUT_TOKENS", defaults, 1200),
    }

    raw_db_path = (
        str(db_path_override)
        if db_path_override is not None
        else _get_str("DB_PATH", defaults, "data/routeops.db")
    )
    db_path = Path(raw_db_path)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path

    return Settings(
        groq_api_key=groq_api_key,
        routeops_api_key=routeops_api_key,
        small_model=small_model,
        medium_model=medium_model,
        large_model=large_model,
        pricing=pricing,
        max_output_tokens=max_output_tokens,
        cache_similarity_threshold=_get_float("CACHE_SIMILARITY_THRESHOLD", defaults, 0.92),
        cache_ttl_seconds=_get_int("CACHE_TTL_SECONDS", defaults, 3600),
        max_prompt_chars=_get_int("MAX_PROMPT_CHARS", defaults, 4000),
        rate_limit_requests=_get_int("RATE_LIMIT_REQUESTS", defaults, 30),
        rate_limit_window_seconds=_get_int("RATE_LIMIT_WINDOW_SECONDS", defaults, 60),
        db_path=db_path,
        eval_cases_path=BASE_DIR / "config" / "eval_cases.json",
    )
