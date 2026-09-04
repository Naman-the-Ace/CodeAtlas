"""Provider detection + LLM factory."""
from __future__ import annotations
import os
from coderag.llm.base import BaseLLM


def build_llm() -> BaseLLM:
    provider = os.environ.get("CODERAG_LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        from coderag.llm.anthropic_client import AnthropicClient
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        model = os.environ.get("CODERAG_MODEL", "claude-3-5-sonnet-20241022")
        return AnthropicClient(api_key=key, model=model)
    elif provider == "openai":
        from coderag.llm.openai_client import OpenAIClient
        key = os.environ.get("OPENAI_API_KEY", "")
        model = os.environ.get("CODERAG_MODEL", "gpt-4o-mini")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAIClient(api_key=key, model=model, base_url=base)
    raise ValueError(f"Unknown LLM provider: {provider!r}")