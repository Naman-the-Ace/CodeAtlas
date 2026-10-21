"""Tests for retry/backoff logic."""
import pytest
from coderag.resilience import with_retry


def test_succeeds_on_first_try():
    calls = []
    def fn():
        calls.append(1)
        return "ok"
    wrapped = with_retry(fn, retries=3, backoff=0)
    assert wrapped() == "ok"
    assert len(calls) == 1


def test_retries_on_failure():
    calls = []
    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("fail")
        return "ok"
    wrapped = with_retry(fn, retries=3, backoff=0)
    assert wrapped() == "ok"
    assert len(calls) == 3


def test_raises_after_max_retries():
    def fn():
        raise RuntimeError("always fails")
    wrapped = with_retry(fn, retries=2, backoff=0)
    with pytest.raises(RuntimeError):
        wrapped()