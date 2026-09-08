"""Grounded answer generator with [n]-citations and token budget."""
from __future__ import annotations
import logging
from coderag.schema import Chunk
from coderag.llm.base import BaseLLM
from coderag.generate.prompts import SYSTEM_PROMPT, build_user_prompt
from coderag.tokenization import count_tokens
from coderag import config

logger = logging.getLogger(__name__)


def _trim_to_budget(chunks: list[Chunk], budget: int) -> list[Chunk]:
    kept, total = [], 0
    for c in chunks:
        t = count_tokens(c.embed_text)
        if total + t > budget:
            break
        kept.append(c)
        total += t
    return kept


class Generator:
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def generate(self, query: str, chunks: list[Chunk], k: int | None = None) -> dict:
        trimmed = _trim_to_budget(chunks, config.CONTEXT_BUDGET_TOKENS)
        if not trimmed:
            return {"answer": "No relevant sources found.", "chunks": [], "model": self.llm.name()}
        prompt = build_user_prompt(query, trimmed)
        answer = self.llm.complete(prompt, system=SYSTEM_PROMPT)
        return {"answer": answer, "chunks": trimmed, "model": self.llm.name()}