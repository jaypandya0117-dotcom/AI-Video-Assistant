"""Shared chat-model factory.

The provider and model come from .env (LLM_PROVIDER, LLM_MODEL), so the LLM can be
swapped without code changes. Any provider supported by LangChain's
init_chat_model works once its integration package is installed, e.g.
google_genai (langchain-google-genai), mistralai, anthropic, openai.
"""

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

DEFAULT_PROVIDER = "google_genai"
# gemini-3.6-flash: newest Flash that was reliably available on the free tier
# (3.7/3.8 Flash returned 503 "high demand" when tested on 2026-11-08).
DEFAULT_MODEL = "gemini-3.6-flash"
# Without a timeout a stuck request retries silently for many minutes.
DEFAULT_TIMEOUT_S = 120
DEFAULT_MAX_RETRIES = 2

# Env vars that hold the API key for common providers (any one is enough).
_PROVIDER_KEYS: dict[str, tuple[str, ...]] = {
    "google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "mistralai": ("MISTRAL_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "groq": ("GROQ_API_KEY",),
}

_rate_limiter: InMemoryRateLimiter | None = None


class LLMConfigError(RuntimeError):
    """Raised when the configured LLM cannot be created (missing key/package)."""


def _shared_rate_limiter() -> InMemoryRateLimiter | None:
    """One limiter for every model instance, if LLM_REQUESTS_PER_MINUTE is set.

    Useful on free tiers, where limits are per project rather than per call site.
    """
    global _rate_limiter
    rpm = os.getenv("LLM_REQUESTS_PER_MINUTE", "").strip()
    if not rpm:
        return None
    if _rate_limiter is None:
        try:
            per_second = float(rpm) / 60.0
        except ValueError as e:
            raise LLMConfigError(f"LLM_REQUESTS_PER_MINUTE must be a number, got '{rpm}'") from e
        _rate_limiter = InMemoryRateLimiter(
            requests_per_second=per_second, check_every_n_seconds=0.1, max_bucket_size=1
        )
    return _rate_limiter


def get_chat_model(temperature: float = 0.3) -> BaseChatModel:
    """Return the configured chat model."""
    provider = os.getenv("LLM_PROVIDER", "").strip() or DEFAULT_PROVIDER
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL

    key_vars = _PROVIDER_KEYS.get(provider)
    if key_vars and not any(os.getenv(v) for v in key_vars):
        raise LLMConfigError(
            f"LLM_PROVIDER={provider} needs one of {', '.join(key_vars)} in .env"
        )

    try:
        timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "").strip() or DEFAULT_TIMEOUT_S)
        max_retries = int(os.getenv("LLM_MAX_RETRIES", "").strip() or DEFAULT_MAX_RETRIES)
    except ValueError as e:
        raise LLMConfigError(f"LLM_TIMEOUT_SECONDS / LLM_MAX_RETRIES must be numbers: {e}") from e

    try:
        return init_chat_model(
            model,
            model_provider=provider,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            rate_limiter=_shared_rate_limiter(),
        )
    except ImportError as e:
        raise LLMConfigError(
            f"LLM_PROVIDER={provider} needs its LangChain integration package: {e}"
        ) from e
