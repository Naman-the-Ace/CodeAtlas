"""OpenAI-compatible endpoint adapter (OpenRouter, Together, Groq, Ollama, Azure...)."""
from __future__ import annotations
import logging
from coderag.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class OpenAIClient(BaseLLM):
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self._client = None

    def _load(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        self._load()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens
        )
        return resp.choices[0].message.content or ""

    def name(self) -> str:
        return f"openai-compat/{self.model}"