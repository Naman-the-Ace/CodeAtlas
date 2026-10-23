# CodeAtlas Workflow

1. Discover files (.gitignore-aware)
2. Chunk on AST boundaries (tree-sitter)
3. Embed + index (VectorStore + BM25)
4. Build dependency graph (imports + Personalized PageRank)
5. Retrieve (Hybrid RRF + Graph + Listwise LLM Rerank)
6. Generate grounded [n]-cited answer + Faithfulness check