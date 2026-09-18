"""Retry/backoff + configurable timeouts for LLM calls."""
from __future__ import annotations
import time
import logging
from functools import wraps
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


def with_retry(fn: Callable[..., T], retries: int = 3, backoff: float = 1.0) -> Callable[..., T]:
    @wraps(fn)
    def wrapper(*args, **kwargs) -> T:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                wait = backoff * (2 ** attempt)
                logger.warning("Attempt %d/%d failed: %s. Retrying in %.1fs...", attempt + 1, retries, exc, wait)
                time.sleep(wait)
        raise last_exc  # type: ignore
    return wrapper