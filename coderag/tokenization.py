"""Token counting and code-aware identifier tokenizer."""
import re

# Rough approximation: 1 token ï¿½ 4 chars (good enough for budget checks without tiktoken).
CHARS_PER_TOKEN = 4


def count_tokens(text: str) -> int:
    """Estimate token count without a full tokenizer (fast path)."""
    return max(1, len(text) // CHARS_PER_TOKEN)


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_code(text: str) -> list[str]:
    """Split code into sub-word tokens for BM25.
    
    Splits camelCase and snake_case identifiers, lowercases everything.
    """
    tokens: list[str] = []
    for m in _IDENT_RE.finditer(text):
        ident = m.group()
        # snake_case ? split on _
        parts = [p for p in ident.split("_") if p]
        for part in parts:
            # camelCase ? split on boundaries
            sub = _CAMEL_RE.sub(" ", part).split()
            tokens.extend(s.lower() for s in sub if len(s) > 1)
    return tokens