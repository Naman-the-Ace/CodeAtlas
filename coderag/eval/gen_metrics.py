"""Generation metrics: faithfulness, answer correctness, citation precision/recall."""
from __future__ import annotations
import re
from coderag.schema import Chunk

CITATION_RE = re.compile(r"\[(\d+)\]")


def citation_indices(answer: str) -> list[int]:
    return [int(m) - 1 for m in CITATION_RE.findall(answer)]  # 0-indexed


def citation_precision(answer: str, chunks: list[Chunk], relevant_files: set[str]) -> float:
    cited_idx = citation_indices(answer)
    if not cited_idx:
        return 0.0
    cited_chunks = [chunks[i] for i in cited_idx if i < len(chunks)]
    hits = sum(c.file_path in relevant_files for c in cited_chunks)
    return hits / len(cited_chunks) if cited_chunks else 0.0


def citation_recall(answer: str, chunks: list[Chunk], relevant_files: set[str]) -> float:
    cited_idx = citation_indices(answer)
    cited_files = {chunks[i].file_path for i in cited_idx if i < len(chunks)}
    if not relevant_files:
        return 1.0
    return len(cited_files & relevant_files) / len(relevant_files)