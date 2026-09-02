"""Anthropic Claude adapter."""
from __future__ import annotations
import logging
from coderag.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class AnthropicClient(BaseLLM):
    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-20241022"):
        self.api_key = api_key
        self.model = model
        self._client = None

    def _load(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        self._load()
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        return resp.content[0].text

    def name(self) -> str:
        return f"anthropic/{self.model}"