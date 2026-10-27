"""Tests for the answer generator."""
import pytest
from coderag.generate.generator import Generator, _trim_to_budget
from coderag.schema import Chunk
from coderag.llm.base import BaseLLM


class StubLLM(BaseLLM):
    def complete(self, prompt, system="", max_tokens=2048):
        return "The answer is in [1] the foo function."
    def name(self):
        return "stub"


def _c(i, code="def foo(): pass"):
    return Chunk(id=f"c{i}", repo="r", file_path=f"f{i}.py", language="python",
                 symbol_name="foo", symbol_type="function", start_line=1, end_line=5,
                 code=code, context_header=f"fn{i}", embed_text=f"fn{i} {code}")


def test_generator_returns_answer():
    gen = Generator(StubLLM())
    result = gen.generate("what is foo?", [_c(0), _c(1)])
    assert "answer" in result
    assert "[1]" in result["answer"]


def test_trim_to_budget_limits():
    chunks = [_c(i, "x" * 1000) for i in range(20)]
    trimmed = _trim_to_budget(chunks, budget=200)
    assert len(trimmed) < 20