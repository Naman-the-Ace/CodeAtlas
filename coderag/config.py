"""Central configuration for CodeAtlas ï¿½ all settings in one place."""
import os


def get(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


# LLM provider
LLM_PROVIDER = get("CODERAG_LLM_PROVIDER", "anthropic")
ANTHROPIC_API_KEY = get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = get("OPENAI_API_KEY")
OPENAI_BASE_URL = get("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL = get("CODERAG_MODEL", "claude-3-5-sonnet-20241022")

# Embedding
EMBED_MODEL = get("CODERAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_TRUST_REMOTE_CODE = get("CODERAG_EMBED_TRUST_REMOTE_CODE", "0") == "1"
EMBED_PREFIX_QUERY = get("CODERAG_EMBED_PREFIX_QUERY", "")
EMBED_PREFIX_DOC = get("CODERAG_EMBED_PREFIX_DOC", "")

# Vector backend
VECTOR_BACKEND = get("CODERAG_VECTOR_BACKEND", "exact")  # "exact" | "hnsw"

# Index
INDEX_DIR = get("CODERAG_INDEX_DIR", ".coderag_index")
MAX_CHUNK_TOKENS = int(get("CODERAG_MAX_CHUNK_TOKENS", "800"))
CONTEXT_BUDGET_TOKENS = int(get("CODERAG_CONTEXT_BUDGET_TOKENS", "6000"))

# Retrieval
HYBRID_ALPHA = float(get("CODERAG_HYBRID_ALPHA", "0.7"))  # dense weight in RRF

# Token savers (all on by default)
DROP_NEGATIVE_RERANK = get("CODERAG_DROP_NEGATIVE_RERANK", "1") == "1"
DEDUP_SOURCES = get("CODERAG_DEDUP_SOURCES", "1") == "1"
MERGE_ADJACENT_SOURCES = get("CODERAG_MERGE_ADJACENT_SOURCES", "1") == "1"
COMPACT_SOURCE_CODE = get("CODERAG_COMPACT_SOURCE_CODE", "1") == "1"