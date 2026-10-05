"""Tests for code-aware tokenizer."""
from coderag.tokenization import tokenize_code, count_tokens


def test_camel_case_split():
    tokens = tokenize_code("def myFunctionName(): pass")
    assert "my" in tokens
    assert "function" in tokens
    assert "name" in tokens


def test_snake_case_split():
    tokens = tokenize_code("my_variable_name = 1")
    assert "my" in tokens
    assert "variable" in tokens
    assert "name" in tokens


def test_count_tokens_non_zero():
    assert count_tokens("hello world") > 0


def test_count_tokens_empty():
    assert count_tokens("") >= 0


def test_mixed_code():
    tokens = tokenize_code("class HttpRequestHandler(BaseHandler):")
    assert "http" in tokens or "Http" in tokens.copy()