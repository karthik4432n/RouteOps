"""Feature-based complexity router (0-100), quality guard, and Groq / Mock client."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

import httpx

from app.config import Settings

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

LARGE_KEYWORDS = (
    "architecture",
    "architect",
    "debug",
    "diagnose",
    "prove",
    "proof",
    "theorem",
    "system design",
    "distributed",
    "race condition",
    "deadlock",
    "concurrency",
    "security audit",
    "trade-off",
    "tradeoff",
    "root cause",
    "refactor",
)

MEDIUM_KEYWORDS = (
    "plan",
    "summarize",
    "summary",
    "explain",
    "compare",
    "difference",
    "outline",
    "pros and cons",
    "review",
    "design",
    "write a",
    "convert",
    "strategy",
    "rewrite",
)

_CODE_PATTERN = re.compile(
    r"(```|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bfunction\s+\w+|\bSELECT\s+.+\s+FROM\b|\bTraceback\b|\bException\b|\bcrash(?:es|ing)?\b)",
    re.IGNORECASE | re.DOTALL,
)
_MULTISTEP_PATTERN = re.compile(
    r"(\bstep\s*1\b|\bstep-by-step\b|\bmulti-step\b|\bfirst\b.+\bthen\b|\n\s*1\.\s+.+\n\s*2\.\s+)",
    re.IGNORECASE | re.DOTALL,
)
_VAGUE_PATTERN = re.compile(
    r"^(?:fix|help|do|check|explain|update|change|solve|handle|make|run|test)(?:\s+(?:it|this|that|me|them))?[.!?]*$",
    re.IGNORECASE,
)
_FACTOID_PATTERN = re.compile(
    r"^(?:what|who|when|where|which|define|how many|how much)\b",
    re.IGNORECASE,
)
_DETAIL_PATTERN = re.compile(
    r"\b(?:detailed|comprehensive|in-depth|thorough|paragraphs|full guide|step-by-step)\b",
    re.IGNORECASE,
)
_CONCISE_PATTERN = re.compile(
    r"\b(?:in one sentence|one line|briefly|short answer)\b",
    re.IGNORECASE,
)
_EXTREME_BREVITY_PATTERN = re.compile(
    r"\b(?:in\s+(?:exactly\s+)?(?:1|one|2|two|3|three)\s+words?|at\s+most\s+(?:1|2|3|4|5)\s+words?|under\s+(?:3|5)\s+words?|1-sentence)\b",
    re.IGNORECASE,
)
_DEEP_TASK_PATTERN = re.compile(
    r"\b(?:prove|proof|theorem|architecture|system\s+design|distributed|detailed|comprehensive|in\s+detail|step-by-step|paragraphs)\b",
    re.IGNORECASE,
)
_REASONING_PATTERN = re.compile(
    r"\b(?:prove|proof|theorem|derive|mathematical|invariant|big-o|complexity)\b",
    re.IGNORECASE,
)
_JSON_REQ_PATTERN = re.compile(
    r"\b(?:json only|in json|valid json|return json|output json)\b",
    re.IGNORECASE,
)
_REFUSAL_PATTERN = re.compile(
    r"\b(?:i need more context|i cannot answer|please provide more details|as an ai,?\s*i cannot|i'm unable to|i am unable to|not enough information)\b",
    re.IGNORECASE,
)


class RouterProviderError(Exception):
    """Raised when the upstream LLM provider fails."""


@dataclass(frozen=True)
class ComplexityAssessment:
    """Result of 0-100 complexity scoring."""

    tier: str  # "small" | "medium" | "large" | "clarify"
    action: str  # "route" | "clarify"
    score: int
    confidence: float
    features: list[str]
    reason: str


@dataclass(frozen=True)
class ModelCallResult:
    """Result from calling a model tier (real Groq or mock)."""

    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    mock_mode: bool
    truncated: bool = False
    max_output_tokens: int = 0


def _dedupe_keyword_hits(hits: list[str]) -> list[str]:
    """Remove near-duplicate prefix/variant keywords from routing reasons."""
    kept: list[str] = []
    for kw in hits:
        norm = kw.replace("-", "")
        if any(
            norm != existing.replace("-", "")
            and (norm in existing.replace("-", "") or existing.replace("-", "") in norm)
            for existing in kept
        ):
            continue
        kept.append(kw)
    return kept


def _is_ambiguous_prompt(text: str) -> bool:
    words = re.findall(r"[a-zA-Z0-9]+", text)
    if not words:
        return True
    if _VAGUE_PATTERN.match(text.strip()):
        return True
    if len(words) <= 2 and not any(w.lower() in ("hi", "hello", "hey") for w in words) and "?" not in text:
        return True
    return False


def score_complexity(prompt: str) -> ComplexityAssessment:
    """Score prompt 0-100 across multiple features and map to small/medium/large or clarify."""
    text = prompt.strip()
    lower = text.lower()
    length = len(text)

    if _is_ambiguous_prompt(text):
        return ComplexityAssessment(
            tier="clarify",
            action="clarify",
            score=10,
            confidence=0.9,
            features=["short vague prompt without context"],
            reason="very short or vague prompt; asking for clarification locally",
        )

    if _EXTREME_BREVITY_PATTERN.search(lower) and _DEEP_TASK_PATTERN.search(lower):
        return ComplexityAssessment(
            tier="clarify",
            action="clarify",
            score=15,
            confidence=0.88,
            features=["conflicting constraints (depth vs extreme brevity)"],
            reason="conflicting constraints detected; asking which constraint to drop",
        )

    score = 0
    features: list[str] = []

    # 1. Length signal
    if length >= 500:
        score += 40
        features.append(f"long prompt ({length} chars)")
    elif length >= 200:
        score += 25
        features.append(f"detailed prompt ({length} chars)")
    elif length >= 80:
        score += 12
    else:
        score += 5

    # 2. Question type
    if _FACTOID_PATTERN.match(lower) and length < 120:
        score += 8
        features.append("direct factoid question")
    elif "?" in text and length >= 80:
        score += 10

    # 3. Code / debug / architecture signals
    large_hits = _dedupe_keyword_hits([kw for kw in LARGE_KEYWORDS if kw in lower])
    has_code = bool(_CODE_PATTERN.search(text))
    if large_hits:
        score += 45
        features.append(f"hard engineering terms ({', '.join(large_hits[:3])})")
    if has_code:
        score += 35
        features.append("contains code or error trace")
        if re.search(r"\b(?:error|crash|bug|fail|failing|fix)\b", lower):
            score += 20
            features.append("code debugging request")

    # 4. Reasoning / math signals
    if _REASONING_PATTERN.search(lower):
        score += 32
        features.append("formal reasoning or proof")

    # 5. Summarise / rewrite / plan signals
    medium_hits = _dedupe_keyword_hits([kw for kw in MEDIUM_KEYWORDS if kw in lower])
    if medium_hits:
        score += 32
        features.append(f"synthesis task ({', '.join(medium_hits[:3])})")

    # 6. Multi-step signals
    if _MULTISTEP_PATTERN.search(text):
        score += 20
        features.append("multi-step instructions")

    # 7. Requested output size
    if _DETAIL_PATTERN.search(lower):
        score += 18
        features.append("requests detailed output")
    elif _CONCISE_PATTERN.search(lower):
        score -= 5
        features.append("requests concise output")

    score = max(0, min(100, score))

    if score < 35:
        tier = "small"
        dist = 35 - score
    elif score < 70:
        tier = "medium"
        dist = min(score - 35, 70 - score)
    else:
        tier = "large"
        dist = score - 70

    confidence = round(min(0.98, 0.58 + (dist / 45.0) * 0.40), 2)
    if not features:
        features.append("short direct prompt")

    reason = f"score {score}/100 ({', '.join(features[:2])})"
    return ComplexityAssessment(
        tier=tier,
        action="route",
        score=score,
        confidence=confidence,
        features=features[:4],
        reason=reason,
    )


def classify_complexity(prompt: str) -> tuple[str, str]:
    """Backward-compatible wrapper returning (tier, reason)."""
    assessment = score_complexity(prompt)
    return assessment.tier, assessment.reason


def evaluate_answer_quality(prompt: str, answer: str, truncated: bool) -> str | None:
    """Return an escalation reason if the answer fails quality checks, else None."""
    cleaned = answer.strip()
    if not cleaned:
        return "empty answer"
    if truncated:
        return "truncated output"

    lower_prompt = prompt.lower()
    if len(cleaned) < 12 and any(
        kw in lower_prompt for kw in ("explain", "summarize", "summary", "list", "compare", "plan", "debug", "code")
    ):
        return "answer too short for task"

    if _REFUSAL_PATTERN.search(cleaned):
        return "model asked for more info on clear prompt"

    if _JSON_REQ_PATTERN.search(lower_prompt):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            json.loads(candidate)
        except ValueError:
            return "invalid JSON format"

    return None


def next_tier(tier: str) -> str | None:
    """Return the next higher tier for escalation, or None if already at large."""
    if tier == "small":
        return "medium"
    if tier == "medium":
        return "large"
    return None


def estimate_tokens(text: str) -> int:
    """Estimate token count locally without external tokenizers."""
    words = len(text.split())
    chars_est = len(text) // 4
    return max(1, max(words, chars_est))


def _sanitize_provider_error(resp: httpx.Response, model: str) -> str:
    """Return a safe, plain error message without org IDs, key fragments, or raw provider bodies."""
    code = resp.status_code
    if code == 429:
        return "Groq rate limit reached. Try again later."
    if code in (401, 403):
        return "Groq authentication failed. Check GROQ_API_KEY."
    if code == 404:
        return f"Groq model '{model}' was not found (HTTP 404)."
    if code == 400:
        return f"Groq rejected the request for model '{model}' (HTTP 400)."
    return f"Groq API error (HTTP {code}) for model '{model}'."


def _model_for_tier(tier: str, settings: Settings) -> str:
    if tier == "small":
        return settings.small_model
    if tier == "medium":
        return settings.medium_model
    return settings.large_model


def _mock_answer(prompt: str, tier: str, model: str) -> str:
    """Generate a helpful, clearly labelled offline mock response."""
    lower = prompt.lower()
    if _JSON_REQ_PATTERN.search(lower):
        return json.dumps({"tier": tier, "model": model, "mock_mode": True, "items": ["LRU", "TTL"]})
    if "capital of france" in lower:
        body = "Paris is the capital of France."
    elif "semantic caching" in lower:
        body = (
            "Semantic caching stores past prompt embeddings and answers so similar "
            "future questions return instantly at zero model cost."
        )
    elif "debug" in lower or "architecture" in lower or "race condition" in lower:
        body = (
            "1. Isolate the failing boundary with structured logs and correlation IDs.\n"
            "2. Check shared mutable state or connection pool contention.\n"
            "3. Add idempotency keys, bounded retries with jitter, and circuit breakers."
        )
    elif "summarize" in lower or "summary" in lower:
        body = (
            "Summary: RouteOps checks the semantic cache first, routes misses by "
            "complexity to small/medium/large models, and logs every dollar saved."
        )
    else:
        snippet = prompt.strip().replace("\n", " ")[:120]
        body = f"Processed your {tier}-tier request cleanly: \"{snippet}\""

    return f"[MOCK MODE • {tier.upper()} • {model}] {body}"


async def call_model(prompt: str, tier: str, settings: Settings) -> ModelCallResult:
    """Call the selected Groq model, or return a clearly labelled mock response."""
    model = _model_for_tier(tier, settings)
    max_tokens = settings.max_output_tokens.get(tier, 600)

    if settings.mock_mode:
        delay_s = {"small": 0.012, "medium": 0.024, "large": 0.040}.get(tier, 0.02)
        await asyncio.sleep(delay_s)
        answer = _mock_answer(prompt, tier, model)
        return ModelCallResult(
            answer=answer,
            model=model,
            input_tokens=estimate_tokens(prompt),
            output_tokens=estimate_tokens(answer),
            mock_mode=True,
            truncated=False,
            max_output_tokens=max_tokens,
        )

    headers = {
        "Authorization": f"Bearer {settings.groq_api_key}",
        "Content-Type": "application/json",
    }
    payload: dict = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise, accurate AI engineering assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    effort_map = {"small": "low", "medium": "medium", "large": "high"}
    if model.startswith("openai/gpt-oss-") and tier in effort_map:
        payload["reasoning_effort"] = effort_map[tier]

    transient_statuses = {429, 500, 502, 503, 504}
    resp: httpx.Response | None = None
    last_error: str | None = None

    async with httpx.AsyncClient(timeout=25.0) as client:
        for attempt in range(2):
            try:
                resp = await client.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=payload,
                )
                if resp.status_code in transient_statuses and attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                break
            except httpx.RequestError as exc:
                last_error = f"Network error contacting Groq API: {type(exc).__name__}"
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                raise RouterProviderError(last_error) from exc

    if resp is None:
        raise RouterProviderError(last_error or "Groq API request failed.")

    if resp.status_code >= 400:
        raise RouterProviderError(_sanitize_provider_error(resp, model))

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RouterProviderError("Groq API returned no choices.")

    answer = (choices[0].get("message") or {}).get("content", "").strip()
    finish_reason = str(choices[0].get("finish_reason") or "").lower()
    usage = data.get("usage") or {}
    in_tok = (
        int(usage["prompt_tokens"])
        if usage.get("prompt_tokens") is not None
        else estimate_tokens(prompt)
    )
    out_tok = (
        int(usage["completion_tokens"])
        if usage.get("completion_tokens") is not None
        else estimate_tokens(answer)
    )

    return ModelCallResult(
        answer=answer,
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        mock_mode=False,
        truncated=(finish_reason == "length"),
        max_output_tokens=max_tokens,
    )
