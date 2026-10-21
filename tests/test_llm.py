"""Tests for LLM adapters."""
import pytest
from coderag.llm.base import BaseLLM


class StubLLM(BaseLLM):
    def complete(self, prompt, system="", max_tokens=2048):
        return f"stub: {prompt[:30]}"
    def name(self):
        return "stub"


def test_stub_llm():
    llm = StubLLM()
    result = llm.complete("hello world")
    assert result.startswith("stub:")
    assert llm.name() == "stub"