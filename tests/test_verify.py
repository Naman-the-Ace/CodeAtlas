"""Tests for faithfulness checker."""
from coderag.verify.faithfulness import check_faithfulness
from coderag.schema import Chunk
from coderag.llm.base import BaseLLM
import re

CITATION_RE = re.compile(r"\[(\d+)\]")


def _c(i):
    return Chunk(id=f"c{i}", repo="r", file_path=f"f{i}.py", language="python",
                 symbol_name=None, symbol_type="function", start_line=1, end_line=5,
                 code="def foo(): return 42", context_header="", embed_text="")


class SupportedLLM(BaseLLM):
    def complete(self, prompt, system="", max_tokens=2048):
        return "SUPPORTED: foo returns 42\nSUPPORTED: function is defined"
    def name(self): return "stub"


class UnsupportedLLM(BaseLLM):
    def complete(self, prompt, system="", max_tokens=2048):
        return "UNSUPPORTED: foo does something else"
    def name(self): return "stub"


def test_faithfulness_high_score():
    result = check_faithfulness("foo returns 42", [_c(0)], SupportedLLM())
    assert result["score"] >= 0.5


def test_faithfulness_low_score():
    result = check_faithfulness("foo does something else", [_c(0)], UnsupportedLLM())
    assert result["score"] == 0.0


def test_faithfulness_no_chunks():
    result = check_faithfulness("anything", [], SupportedLLM())
    assert result["score"] == 0.0