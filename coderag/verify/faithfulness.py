"""RAGAS-style faithfulness check: each claim verified against cited source."""
from __future__ import annotations
import re
import logging
from coderag.schema import Chunk
from coderag.llm.base import BaseLLM

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d+)\]")

FAITHFULNESS_PROMPT = """Given a code answer and its cited source snippets, check if each factual claim in the answer is supported by the cited source.

Answer: {answer}

Sources:
{sources}

For each claim, respond with:
- SUPPORTED: <claim>  (if the claim is directly supported by the cited source)
- UNSUPPORTED: <claim>  (if the claim is not supported or contradicted)

Be strict: only mark SUPPORTED if the evidence is explicit in the source."""


def check_faithfulness(answer: str, chunks: list[Chunk], llm: BaseLLM) -> dict:
    if not chunks:
        return {"score": 0.0, "supported": 0, "total": 0}
    sources = "\n\n".join(
        f"[{i+1}] {c.file_path}:{c.start_line}-{c.end_line}\n{c.code[:500]}"
        for i, c in enumerate(chunks)
    )
    prompt = FAITHFULNESS_PROMPT.format(answer=answer, sources=sources)
    try:
        resp = llm.complete(prompt)
        supported = resp.count("SUPPORTED:") - resp.count("UNSUPPORTED:")
        total = resp.count("SUPPORTED:") + resp.count("UNSUPPORTED:") - resp.count("UNSUPPORTED:")
        total_all = resp.count("SUPPORTED:") + resp.count("UNSUPPORTED:")
        score = max(0.0, supported) / max(total_all, 1)
        return {"score": round(score, 3), "supported": max(0, supported), "total": total_all, "raw": resp}
    except Exception as e:
        logger.warning("Faithfulness check failed: %s", e)
        return {"score": -1.0, "error": str(e)}