"""Core data model for CodeAtlas."""
from dataclasses import dataclass, field


@dataclass
class Chunk:
    """A single indexed code unit ï¿½ the atomic retrieval element."""
    id: str                      # stable: sha1(f"{file_path}:{start_line}-{end_line}")
    repo: str
    file_path: str               # relative to repo root ï¿½ the citation anchor
    language: str
    symbol_name: str | None      # qualified, e.g. "Router.dispatch"
    symbol_type: str             # "function" | "method" | "class" | "module"
    start_line: int              # 1-indexed, inclusive
    end_line: int
    code: str                    # raw source of the span
    context_header: str          # synthesised location/signature context
    embed_text: str              # context_header + "\n\n" + code ï¿½ what gets embedded
    git_sha: str = ""            # commit indexed at ï¿½ for incremental reindex
    score: float = 0.0           # retrieval score (populated at query time)
    metadata: dict = field(default_factory=dict)