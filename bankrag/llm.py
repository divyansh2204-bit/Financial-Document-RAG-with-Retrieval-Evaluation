"""Local LLM access through Ollama's HTTP API (no paid API). The client is an interface so tests can mock it."""
from __future__ import annotations

from typing import Protocol

import requests

from .config import Settings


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
