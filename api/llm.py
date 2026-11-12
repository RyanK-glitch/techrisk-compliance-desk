"""LLM providers behind one small interface.

This is the ONLY file that knows about specific providers. Everything else calls
get_llm() and then llm.generate(system, prompt). To add a provider, write a class
with a generate() method and register it in PROVIDERS.

Settings (environment variables):
    LLM_PROVIDER   gemini | ollama               (default: gemini)
    LLM_MODEL      model id for that provider    (default: see DEFAULT_MODELS)
    GEMINI_API_KEY required for gemini; never hard-code or commit it
    OLLAMA_URL     default http://localhost:11434
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from typing import Protocol


class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str:
        """Return the model's text reply. Temperature 0 so answers are repeatable."""
        ...


class GeminiLLM:
    """Google Gemini via the google-genai SDK."""

    def __init__(self, model: str):
        from google import genai  # imported here so other providers don't need the SDK

        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise RuntimeError("GEMINI_API_KEY is not set. Get a key from Google AI Studio and export it.")
        self.name = f"gemini/{model}"
        self.model = model
        self.client = genai.Client()  # reads GEMINI_API_KEY from the environment

    def generate(self, system: str, prompt: str) -> str:
        from google.genai import errors, types

        config = types.GenerateContentConfig(system_instruction=system, temperature=0)
        for attempt in range(5):
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
                return response.text or ""
            except errors.APIError as e:
                if e.code == 429 and "PerDay" in str(e):  # waiting won't help until the quota resets
                    raise RuntimeError(f"Gemini daily request quota reached for {self.model}.") from e
                if e.code not in (429, 500, 503) or attempt == 4:
                    raise
                time.sleep(2 ** attempt * 5)  # per-minute limit or overload: back off and retry
        return ""


class OllamaLLM:
    """A local model served by Ollama, called through its REST API (no extra dependency)."""

    def __init__(self, model: str):
        self.name = f"ollama/{model}"
        self.model = model
        self.url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"

    def generate(self, system: str, prompt: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "think": False,  # qwen3 "thinking" is slow and not needed here
            "options": {"temperature": 0},
        }
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            text = json.load(response)["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


PROVIDERS = {"gemini": GeminiLLM, "ollama": OllamaLLM}
DEFAULT_MODELS = {"gemini": "gemini-3.6-flash", "ollama": "qwen3:8b"}


def get_llm(provider: str | None = None, model: str | None = None) -> LLM:
    provider = provider or os.environ.get("LLM_PROVIDER", "gemini")
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {provider!r}")
    model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[provider]
    return PROVIDERS[provider](model)
