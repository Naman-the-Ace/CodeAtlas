"""Tests for query routing and repair."""
from coderag.retrieve.routing import classify_query, repair_query


def test_lookup_on_identifier():
    assert classify_query("What does ConnectionPoolManager do?") == "lookup"


def test_hybrid_on_prose():
    assert classify_query("How does the system handle rate limiting under load?") == "hybrid"


def test_repair_strips_trailing_question_mark():
    assert repair_query("what is foo?") == "what is foo"


def test_repair_strips_whitespace():
    assert repair_query("  find the logger  ") == "find the logger"