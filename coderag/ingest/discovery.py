"""File discovery: .gitignore-aware walker with language detection."""
import os
from pathlib import Path
from typing import Iterator
import pathspec

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "dist", "build", "__pycache__", ".coderag_index"}
SKIP_EXT  = {".pyc", ".pyo", ".lock", ".sum", ".min.js", ".min.css", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".woff", ".woff2", ".ttf"}
MAX_FILE_BYTES = 1_048_576  # 1 MB
MAX_FILE_LINES = 5000

EXT_LANG = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".go": "go",
    ".rs": "rust", ".rb": "ruby", ".java": "java", ".c": "c", ".cpp": "cpp",
    ".h": "c", ".hpp": "cpp", ".cs": "csharp", ".php": "php", ".kt": "kotlin",
    ".scala": "scala", ".swift": "swift", ".lua": "lua", ".sh": "bash",
    ".pl": "perl", ".m": "objc", ".md": "markdown", ".yaml": "yaml", ".yml": "yaml",
    ".json": "json", ".toml": "toml",
}


def _load_gitignore(root: Path) -> pathspec.PathSpec | None:
    gi = root / ".gitignore"
    if gi.exists():
        return pathspec.PathSpec.from_lines("gitwildmatch", gi.read_text().splitlines())
    return None


def discover_files(root: str | Path) -> Iterator[tuple[Path, str]]:
    """Yield (path, language) pairs for all indexable files under root."""
    root = Path(root).resolve()
    spec = _load_gitignore(root)
    for dirpath, dirs, files in os.walk(root):
        dp = Path(dirpath)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in files:
            fp = dp / fname
            rel = fp.relative_to(root)
            if spec and spec.match_file(str(rel)):
                continue
            ext = fp.suffix.lower()
            if ext in SKIP_EXT:
                continue
            if fp.stat().st_size > MAX_FILE_BYTES:
                continue
            lang = EXT_LANG.get(ext, "text")
            yield fp, lang