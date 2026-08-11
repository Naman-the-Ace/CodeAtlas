"""AST-boundary code chunker using tree-sitter."""
import hashlib
import logging
from pathlib import Path

from coderag.schema import Chunk
from coderag.tokenization import count_tokens
from coderag.ingest.grammars import load_grammar
from coderag.ingest.languages import PRECISE_LANGS

logger = logging.getLogger(__name__)
MAX_TOKENS = 800


def _make_id(file_path: str, start: int, end: int) -> str:
    raw = f"{file_path}:{start}-{end}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _build_header(file_path: str, symbol: str | None, sym_type: str) -> str:
    parts = [f"File: {file_path}"]
    if symbol:
        parts.append(f"{sym_type.capitalize()}: {symbol}")
    return " | ".join(parts)


def chunk_file(file_path: Path, repo_root: Path, language: str, repo: str = "") -> list[Chunk]:
    """Chunk a file into Chunk objects at AST boundaries."""
    try:
        source = file_path.read_bytes()
    except OSError:
        return []
    rel = str(file_path.relative_to(repo_root))
    grammar = load_grammar(language)
    if grammar is None or language not in PRECISE_LANGS:
        return _window_chunks(source.decode("utf-8", "replace"), rel, language, repo)
    return _ast_chunks(source, rel, language, repo, grammar)


def _ast_chunks(source: bytes, rel: str, lang: str, repo: str, grammar) -> list[Chunk]:
    from tree_sitter import Parser
    parser = Parser(grammar)
    tree = parser.parse(source)
    spec = PRECISE_LANGS[lang]
    text = source.decode("utf-8", "replace")
    lines = text.splitlines(keepends=True)
    chunks: list[Chunk] = []

    def walk(node, class_path: list[str]):
        for child in node.children:
            if child.type in spec.node_types:
                name_node = child.child_by_field_name("name")
                name = name_node.text.decode() if name_node else "<anonymous>"
                qualified = ".".join(class_path + [name])
                sym_type = "method" if class_path else child.type.replace("_definition", "").replace("_declaration", "")
                sl, el = child.start_point[0] + 1, child.end_point[0] + 1
                code = "".join(lines[sl - 1:el])
                header = _build_header(rel, qualified, sym_type)
                chunks.append(Chunk(
                    id=_make_id(rel, sl, el), repo=repo, file_path=rel,
                    language=lang, symbol_name=qualified, symbol_type=sym_type,
                    start_line=sl, end_line=el, code=code,
                    context_header=header, embed_text=f"{header}\n\n{code}",
                ))
                if "class" in child.type:
                    walk(child, class_path + [name])
            else:
                walk(child, class_path)

    walk(tree.root_node, [])
    # Module-level chunk for imports + top-level code
    if lines:
        code = "".join(lines[:min(50, len(lines))])
        header = _build_header(rel, None, "module")
        chunks.insert(0, Chunk(
            id=_make_id(rel, 1, min(50, len(lines))), repo=repo, file_path=rel,
            language=lang, symbol_name=None, symbol_type="module",
            start_line=1, end_line=min(50, len(lines)), code=code,
            context_header=header, embed_text=f"{header}\n\n{code}",
        ))
    return chunks


def _window_chunks(text: str, rel: str, lang: str, repo: str, window: int = 60, overlap: int = 10) -> list[Chunk]:
    lines = text.splitlines(keepends=True)
    chunks = []
    i = 0
    while i < len(lines):
        end = min(i + window, len(lines))
        code = "".join(lines[i:end])
        header = _build_header(rel, None, "window")
        chunks.append(Chunk(
            id=_make_id(rel, i + 1, end), repo=repo, file_path=rel,
            language=lang, symbol_name=None, symbol_type="window",
            start_line=i + 1, end_line=end, code=code,
            context_header=header, embed_text=f"{header}\n\n{code}",
        ))
        i += window - overlap
    return chunks