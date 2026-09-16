"""Golden set scaffolder: generate question templates from an indexed codebase."""
from __future__ import annotations
import json
from pathlib import Path
from coderag.index.store import CodeIndex


def scaffold_golden(index: CodeIndex, output: Path, n: int = 50):
    """Write a stub golden_questions.jsonl from indexed files."""
    files = list({c.file_path for c in index._chunks})[:n]
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for fp in files:
            rec = {
                "question": f"What does {fp} do?",
                "relevant_files": [fp],
                "reference_answer": "",
            }
            f.write(json.dumps(rec) + "\n")