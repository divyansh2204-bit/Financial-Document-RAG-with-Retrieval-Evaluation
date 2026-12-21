"""LLM access: local Ollama (default) or Groq's hosted API (LLM_PROVIDER=groq, used by the cloud demo).

The client is an interface so tests can mock it."""
from __future__ import annotations

from typing import Protocol

import requests

from .config import Settings, groq_api_key


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model: str

    def generate(self, system: str, user: str) -> str: ...


class OllamaClient:
    def __init__(self, settings: Settings | None = None, model: str | None = None, temperature: float | None = None,
                 num_ctx: int | None = None):
        s = settings or Settings()
        self.base_url = s.ollama_base_url.rstrip("/")
        self.model = model or s.ollama_model
        self.temperature = s.temperature if temperature is None else temperature
        self.num_ctx = num_ctx or s.num_ctx
        self.timeout = s.timeout_s
        self.last_usage: dict = {}

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "seed": 42},
        }
        try:
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(f"Cannot reach Ollama at {self.base_url}: {e}. Start it with `ollama serve`.") from e
        if r.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {r.status_code}: {r.text[:300]}. "
                           f"Is the model pulled? Try `ollama pull {self.model}`.")
        data = r.json()
        self.last_usage = {"prompt_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count"),
                           "num_ctx": self.num_ctx}
        return data["message"]["content"]


def list_ollama_models(settings: Settings | None = None) -> list[str]:
    s = settings or Settings()
    try:
        r = requests.get(f"{s.ollama_base_url.rstrip('/')}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException:
        return []


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MAX_OUTPUT_TOKENS = 800  # includes the model's (low-effort) reasoning tokens


# gpt-oss often writes 【S1】, narrow/no-break spaces and non-breaking hyphens. Mapped to plain characters so that the
# citation and figure checks can read the answer; the wording is not changed.
_PLAIN = str.maketrans({"【": "[", "】": "]", "\u00a0": " ", "\u2007": " ", "\u2009": " ", "\u202f": " ", "\u2011": "-"})


def clean_groq_text(text: str) -> str:
    return text.translate(_PLAIN)


class LLMRateLimitError(LLMError):
    """HTTP 429. `retry_after` is the wait in seconds when the provider states one."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class GroqClient:
    """Groq's OpenAI-compatible chat completions. Error messages never contain the key or the response body."""

    def __init__(self, settings: Settings | None = None, model: str | None = None, temperature: float = 0.0,
                 max_output_tokens: int = GROQ_MAX_OUTPUT_TOKENS, timeout_s: float = 60.0):
        s = settings or Settings()
        self.model = model or s.groq_model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout_s
        self.last_usage: dict = {}

    def generate(self, system: str, user: str) -> str:
        self.last_usage = {}
        key = groq_api_key()
        if not key:
            raise LLMError("Live answers are not configured (GROQ_API_KEY is not set).")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature, "seed": 42, "stream": False,
            "max_completion_tokens": self.max_output_tokens,
        }
        if "gpt-oss" in self.model:
            payload |= {"reasoning_effort": "low", "include_reasoning": False}
        try:
            r = requests.post(GROQ_URL, json=payload, headers={"Authorization": f"Bearer {key}"}, timeout=self.timeout)
        except requests.Timeout:
            raise LLMError("Groq did not answer in time. Please try again in a minute.") from None
        except (requests.RequestException, ValueError):
            raise LLMError("Could not reach Groq. Please try again in a minute.") from None
        if r.status_code == 429:
            wait = _retry_after_seconds(r.headers.get("retry-after"))
            hint = f"Try again in about {wait:.0f} seconds." if wait else "Try again in a minute."
            raise LLMRateLimitError(f"Groq's free rate limit has been reached. {hint}", wait)
        if r.status_code in (401, 403):
            raise LLMError("Groq rejected the configured API key. The app owner needs to check it.")
        if r.status_code == 413:
            raise LLMError("The question and its passages are too long for Groq's free limit.")
        if r.status_code >= 500:
            raise LLMError(f"Groq is temporarily unavailable (HTTP {r.status_code}). Please try again later.")
        if r.status_code != 200:
            raise LLMError(f"Groq could not process the request (HTTP {r.status_code}).")
        try:
            data = r.json()
            content = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("Groq returned an unexpected response.") from None
        self.last_usage = {"prompt_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                           "total_tokens": usage.get("total_tokens")}
        if not content.strip():
            raise LLMError("The model used its output limit without giving an answer. Try a simpler question.")
        return clean_groq_text(content)


def _retry_after_seconds(value: str | None) -> float | None:
    try:
        return max(0.0, float(value)) if value else None
    except ValueError:
        return None


def make_llm(settings: Settings | None = None, model: str | None = None, temperature: float | None = None) -> LLMClient:
    """The client for `LLM_PROVIDER`: 'ollama' (default) or 'groq'."""
    s = settings or Settings()
    if s.llm_provider == "ollama":
        return OllamaClient(s, model=model, temperature=temperature)
    if s.llm_provider == "groq":
        return GroqClient(s, model=model, temperature=temperature or 0.0)
    raise ValueError(f"unknown LLM_PROVIDER {s.llm_provider!r} (use 'ollama' or 'groq')")


def list_models(settings: Settings | None = None) -> list[str]:
    """Models that can be used right now with the configured provider ([] if unavailable)."""
    s = settings or Settings()
    if s.llm_provider == "groq":
        return [s.groq_model] if groq_api_key() else []
    return list_ollama_models(s)
