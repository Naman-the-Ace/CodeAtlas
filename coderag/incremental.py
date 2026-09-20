"""Incremental reindex: content-hash + git-diff delta updates."""
from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_manifest(index_dir: Path) -> dict[str, str]:
    mf = index_dir / "manifest.json"
    if mf.exists():
        return json.loads(mf.read_text())
    return {}


def save_manifest(index_dir: Path, manifest: dict[str, str]):
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def changed_files(repo_root: Path, manifest: dict[str, str], all_files: list[Path]) -> tuple[list[Path], list[str]]:
    """Return (files_to_reindex, files_to_delete)."""
    to_add: list[Path] = []
    current = {str(f.relative_to(repo_root)): file_hash(f) for f in all_files}
    for rel, h in current.items():
        if manifest.get(rel) != h:
            to_add.append(repo_root / rel)
    to_delete = [rel for rel in manifest if rel not in current]
    return to_add, to_delete