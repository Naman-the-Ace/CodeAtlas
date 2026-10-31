# Changelog

## [0.2.0] - 2026-10-31

### Added
- LLM reranker: listwise reasoning over candidate pool (significant MRR/NDCG improvement)
- HNSW vector backend: 16x faster queries at 200k+ chunks
- MCP server: search_code + answer_question tools for Claude Code / Cursor
- Incremental reindex: content-hash + git-diff delta updates
- Graph visualiser + live localhost server
- Bootstrap confidence intervals and paired significance testing in eval harness

### Changed
- Project renamed to **CodeAtlas: Graph-Enhanced Codebase RAG and Intelligence Engine**
- README completely rewritten with full architecture docs and eval table
- pyproject.toml: version bump to 0.2.0

### Fixed
- RRF fusion now correctly weights dense vs BM25 by alpha parameter
- Chunker correctly handles files with no parseable AST nodes (falls back to window)