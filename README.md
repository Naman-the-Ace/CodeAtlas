# CodeAtlas: Graph-Enhanced Codebase RAG and Intelligence Engine

<div align="center">

![Version](https://img.shields.io/badge/CodeAtlas-v0.2.0-6C63FF?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-Pytest-brightgreen?style=for-the-badge)
![Lint](https://img.shields.io/badge/Lint-Ruff-blue?style=for-the-badge)
![LLM](https://img.shields.io/badge/LLM-Anthropic%20%7C%20OpenAI--Compatible-blueviolet?style=for-the-badge)
![Author](https://img.shields.io/badge/Author-Naman%20Agrawal-orange?style=for-the-badge)

**Ask anything about your codebase. Get grounded, graph-aware, citation-backed answers.**

*Designed and built by [Naman Agrawal](https://github.com/Naman-the-Ace)*

[Overview](#overview) · [Architecture](#architecture) · [Workflow & Request Flow](#complete-workflow--request-flow) · [API & CLI Reference](#api--cli-reference) · [Configuration](#configuration-reference) · [Quick Start](#quick-start) · [Evaluation](#evaluation-harness)

</div>

---

## Table of Contents

1. [Overview](#overview)
2. [Why CodeAtlas?](#why-codeatlas)
3. [Key Features](#key-features)
4. [Architecture](#architecture)
   - [High-Level System Diagram](#high-level-system-diagram)
   - [Subsystem Breakdown](#subsystem-breakdown)
   - [Repository & Module Map](#repository--module-map)
5. [Complete Workflow & Request Flow](#complete-workflow--request-flow)
   - [Phase A: Index-Time Pipeline](#phase-a-index-time-pipeline-step-by-step)
   - [Phase B: Query-Time Pipeline](#phase-b-query-time-pipeline-step-by-step)
   - [Phase C: Incremental Reindex Flow](#phase-c-incremental-reindex-flow)
   - [Phase D: MCP Agent Tool Flow](#phase-d-mcp-agent-tool-flow)
6. [Core Technical Concepts](#core-technical-concepts)
   - [1. The Chunk Data Model](#1-the-chunk-data-model)
   - [2. AST-Boundary Chunking](#2-ast-boundary-chunking)
   - [3. Hybrid Search & Reciprocal Rank Fusion (RRF)](#3-hybrid-search--reciprocal-rank-fusion-rrf)
   - [4. Code Dependency Graph & Personalized PageRank](#4-code-dependency-graph--personalized-pagerank)
   - [5. Listwise LLM Reranking](#5-listwise-llm-reranking)
   - [6. Grounded Generation, Citations & Abstain Path](#6-grounded-generation-citations--abstain-path)
   - [7. RAGAS-Style Faithfulness Verification](#7-ragas-style-faithfulness-verification)
7. [API & CLI Reference](#api--cli-reference)
   - [CLI Commands](#cli-commands)
   - [Python SDK / API Flow](#python-sdk--api-flow)
   - [MCP Server Tools](#mcp-server-tools)
8. [Configuration Reference](#configuration-reference)
9. [Quick Start](#quick-start)
10. [Language Support](#language-support)
11. [Evaluation Harness](#evaluation-harness)
12. [Development & Testing](#development--testing)
13. [Roadmap](#roadmap)
14. [License](#license)

---

## Overview

**CodeAtlas** is an end-to-end **Graph-Enhanced Retrieval-Augmented Generation (RAG) and Code Intelligence Engine** built for understanding complex software repositories.

When you point CodeAtlas at a repository, it does not treat source files like plain prose. Instead, it:

1. **Parses code on AST boundaries** using `tree-sitter` (functions, methods, classes, and module headers become clean, self-contained chunks).
2. **Builds dual retrieval indices**: a dense semantic vector index (`sentence-transformers`, exact brute-force or HNSW) and a code-aware lexical BM25 index (`rank-bm25`).
3. **Constructs a Code Dependency Graph** capturing imports, calls, and class-method containment, traversable with **Personalized PageRank (PPR)**.
4. **Fuses & reranks candidates** via **Reciprocal Rank Fusion (RRF)** and an optional **Listwise LLM Reranker**.
5. **Generates grounded answers** with inline `[n]` file-and-line citations, an explicit **abstain path** when evidence is missing, and **LLM-as-judge faithfulness verification**.

---

## Why CodeAtlas?

Traditional code search and naive RAG systems each hit a ceiling:

| Approach | What It Handles Well | Where It Breaks Down |
|---|---|---|
| **grep / ripgrep** | Exact symbol or string lookup | Misses conceptual/semantic questions ("how is rate limiting enforced?") |
| **Naive Character-Window RAG** | Basic semantic similarity | Splits functions mid-body, loses class/file context, misses exact identifiers |
| **Dense-Only Code RAG** | Natural-language descriptions | Fails on exact symbol names like `ConnectionPoolManager` or error codes |
| **Direct LLM Context Stuffing** | Small scripts | Exceeds context limits on real repos, hallucinates without strict grounding |

**CodeAtlas** solves all four failure modes together:
- **AST chunking** keeps functions and classes intact and prepends a `context_header` (`File: ... | Function: ...`).
- **Hybrid Dense + BM25 + RRF** captures both semantic intent and exact identifier tokens.
- **Dependency Graph + Personalized PageRank** surfaces structurally connected modules (e.g., imported helpers and callers) that pure similarity search misses.
- **Faithfulness Verification + Abstain Path** prevents silent hallucinations.

---

## Key Features

### Retrieval & Graph Intelligence
- **AST-Boundary Chunking**: Hand-tuned specs for 18 languages + generic `tree-sitter` support for ~165 languages via `tree-sitter-language-pack`, with overlapping line-window fallback so nothing is ever dropped.
- **Code-Aware Tokenization**: Splits `camelCase` and `snake_case` identifiers cleanly for BM25 lexical matching.
- **Hybrid Dense + BM25 Search**: Fused with **Reciprocal Rank Fusion (RRF)**, avoiding fragile score-scale calibration.
- **Code Dependency Graph + PPR**: Extracts import/call relationships and runs Personalized PageRank from top retrieved seed files to pull in structurally essential context.
- **Listwise LLM Reranker**: Evaluates the candidate pool collectively in a single pass to sharpen top-k ranking (MRR & NDCG).
- **Pluggable Vector Backends**: Exact numpy cosine matmul by default (fast up to ~40k chunks) + optional `hnswlib` HNSW approximate nearest-neighbor backend for large repositories.

### Grounded Generation & Verification
- **Inline `[n]` Citations**: Every factual claim maps directly to a retrieved chunk (`file_path:start_line-end_line`).
- **Enforced Abstain Path**: If the retrieved sources do not cover the question, the model explicitly abstains rather than guessing.
- **Token Budget & Context Savers**: Enforces `CONTEXT_BUDGET_TOKENS` with deduplication, negative-rerank filtering, adjacent chunk merging, and compaction.
- **Faithfulness Judge**: Post-generation RAGAS-style verification labels claims as `SUPPORTED` or `UNSUPPORTED` against cited snippets and computes a faithfulness score.

### Developer & Agent Experience
- **Provider-Agnostic LLM Layer**: Works out of the box with **Anthropic Claude** or any **OpenAI-compatible** endpoint (OpenAI, OpenRouter, Groq, Together, Azure, local Ollama, LM Studio, vLLM).
- **MCP Server**: Exposes `search_code` and `answer_question` tools via Model Context Protocol for Claude Code, Cursor, and Claude Desktop.
- **Interactive Graph Visualizer & Live Server**: Generates standalone `vis-network` HTML visualizations and serves a localhost graph editor with persistent edits.
- **Incremental Reindexing**: Content-hash manifest (`manifest.json`) + git diff tracking re-indexes only modified or newly added files.
- **Rigorous Evaluation Harness**: File-granular Recall@k, Precision@k, MRR, NDCG@k, 95% bootstrap confidence intervals, paired bootstrap significance tests, and golden-set scaffolding.

---

## Architecture

### High-Level System Diagram

```
+===========================================================================+
|                              CODEATLAS ENGINE                             |
+===========================================================================+
|                                                                           |
|  [1] INGESTION LAYER                                                      |
|      discovery.py (.gitignore + size/ext filters)                         |
|           |                                                               |
|           v                                                               |
|      chunker.py + languages.py + grammars.py (tree-sitter AST boundaries) |
|           |                                                               |
|           +---------------------------+------------------------+          |
|           |                           |                        |          |
|           v                           v                        v          |
|  [2] DENSE INDEX             [3] LEXICAL INDEX        [4] CODE GRAPH      |
|      embedder.py                 bm25_index.py            code_graph.py   |
|      (SentenceTransformer)       (tokenize_code +         (imports/calls/ |
|           |                       BM25Okapi)               containment)   |
|           v                           |                        |          |
|      vector_store.py /                |                   viz.py /        |
|      hnsw_store.py                    |                   server.py       |
|           |                           |                        |          |
|           +-------------+-------------+                        |          |
|                         |                                      |          |
|                         v                                      |          |
|               CodeIndex (store.py)                             |          |
|                         |                                      |          |
+=========================|======================================|==========+
                          |                                      |
                          v                                      v
+===========================================================================+
|                          QUERY & GENERATION PIPELINE                      |
+===========================================================================+
|                                                                           |
|  User Query ---> routing.py (repair_query + classify_query)               |
|                       |                                                   |
|                       +---> Dense Top-2k (vector_store)                   |
|                       +---> BM25 Top-2k  (bm25_index)                     |
|                       |                                                   |
|                       v                                                   |
|                 retriever.py: Reciprocal Rank Fusion (RRF)                |
|                       |                                                   |
|                       v                                                   |
|                 Graph Augmentation: Personalized PageRank (code_graph.py) |
|                       |                                                   |
|                       v                                                   |
|                 rerank.py: Optional Listwise LLMReranker                  |
|                       |                                                   |
|                       v                                                   |
|                 generator.py + prompts.py: Context Budget + [n] Citations |
|                       |                                                   |
|                       v                                                   |
|                 faithfulness.py: RAGAS-style Claim Verification           |
|                       |                                                   |
|                       v                                                   |
|                 Grounded Response + Faithfulness Score + Source Chunks    |
|                                                                           |
+===========================================================================+
```

### Subsystem Breakdown

| Subsystem | Package / File | Responsibility |
|---|---|---|
| **Schema & Config** | `coderag/schema.py`, `coderag/config.py` | Defines `Chunk` dataclass and centralizes all environment-driven settings. |
| **Tokenization** | `coderag/tokenization.py` | Fast token budget estimator (`count_tokens`) and `camelCase`/`snake_case` splitter (`tokenize_code`). |
| **Ingestion** | `coderag/ingest/` | `.gitignore`-aware file discovery, grammar loading, 18 precise language specs, AST chunking + window fallback. |
| **Embedding** | `coderag/embed/embedder.py` | Lazy-loaded `SentenceTransformer` wrapper supporting query/document prefixes and remote code models. |
| **Indexing** | `coderag/index/` | Exact numpy `VectorStore`, approximate `HNSWStore`, `BM25Index`, and unified `CodeIndex` persistence. |
| **Code Graph** | `coderag/graph/` | Import/dependency extraction, Personalized PageRank (`personalized_pagerank`), HTML visualizer, and localhost server. |
| **Retrieval** | `coderag/retrieve/` | Query routing/repair, `HybridRetriever` with RRF, `CrossEncoderReranker`, and `LLMReranker`. |
| **Generation** | `coderag/generate/` | Context budget trimming, system/user prompt assembly, grounded `[n]`-cited answer generation. |
| **Verification** | `coderag/verify/faithfulness.py` | Post-generation LLM-as-judge verifying claims against cited chunks. |
| **LLM Adapters** | `coderag/llm/` | `BaseLLM` interface, `AnthropicClient`, `OpenAIClient`, and `build_llm()` factory. |
| **Resilience** | `coderag/resilience.py` | Exponential backoff retry wrapper (`with_retry`) for transient API failures. |
| **Incremental** | `coderag/incremental.py` | SHA-256 file manifest tracking for fast delta reindexing. |
| **Interfaces** | `coderag/cli.py`, `coderag/mcp_server.py` | CLI commands (`index`, `query`, `search`, etc.) and MCP server tools (`search_code`, `answer_question`). |
| **Evaluation** | `coderag/eval/` | Retrieval metrics, bootstrap CIs, paired significance tests, generation metrics, golden scaffolder, eval runner. |

### Repository & Module Map

```
CodeAtlas/
├── coderag/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                  # CLI entrypoint (coderag)
│   ├── config.py               # Central configuration from env vars
│   ├── incremental.py          # Content-hash manifest & delta detection
│   ├── mcp_server.py           # MCP server (search_code, answer_question)
│   ├── resilience.py           # Retry/backoff decorator
│   ├── schema.py               # Chunk dataclass
│   ├── tokenization.py         # Token counter + code-aware tokenizer
│   ├── ingest/
│   │   ├── discovery.py        # .gitignore-aware walker + filters
│   │   ├── languages.py        # Precise LangSpec definitions
│   │   ├── grammars.py         # tree-sitter grammar loader
│   │   └── chunker.py          # AST-boundary + window fallback chunker
│   ├── embed/
│   │   └── embedder.py         # SentenceTransformer wrapper
│   ├── index/
│   │   ├── vector_store.py     # Exact cosine similarity store
│   │   ├── hnsw_store.py       # HNSW approximate nearest neighbor store
│   │   ├── bm25_index.py       # BM25Okapi lexical index
│   │   └── store.py            # Unified CodeIndex facade
│   ├── graph/
│   │   ├── code_graph.py       # Dependency graph + Personalized PageRank
│   │   ├── viz.py              # vis-network HTML generator
│   │   └── server.py           # Localhost graph server
│   ├── retrieve/
│   │   ├── routing.py          # Query classification & repair
│   │   ├── retriever.py        # HybridRetriever + rrf_fuse
│   │   └── rerank.py           # CrossEncoderReranker + LLMReranker
│   ├── generate/
│   │   ├── prompts.py          # System & user prompt templates
│   │   └── generator.py        # Grounded Generator + budget trimming
│   ├── verify/
│   │   └── faithfulness.py     # RAGAS-style claim verification
│   ├── llm/
│   │   ├── base.py             # BaseLLM abstract class
│   │   ├── anthropic_client.py # Anthropic Claude client
│   │   ├── openai_client.py    # OpenAI-compatible client
│   │   └── deps.py             # build_llm() factory
│   └── eval/
│       ├── metrics.py          # Recall@k, Precision@k, MRR, NDCG@k
│       ├── bootstrap.py        # Bootstrap CIs + paired significance
│       ├── gen_metrics.py      # Citation precision & recall
│       ├── scaffold.py         # Golden set scaffolder
│       └── run.py              # Evaluation runner
├── tests/                      # Unit & integration tests (torch-free)
├── scripts/                    # Secret scanner & ablation scripts
├── data/                       # Golden question dataset
├── .github/workflows/          # CI workflow (ruff + pytest)
├── .env.example                # Environment variable template
├── CHANGELOG.md                # Release notes
├── pyproject.toml              # Package metadata & optional extras
└── requirements.txt            # Core dependencies
```

---

## Complete Workflow & Request Flow

### Phase A: Index-Time Pipeline (Step by Step)

When you run `coderag index /path/to/repo`, the following sequence executes:

```
1. DISCOVER FILES (coderag/ingest/discovery.py)
   - Resolves repo root and loads `.gitignore` via `pathspec`.
   - Walks directory tree, skipping `.git`, `.venv`, `node_modules`, `dist`, `build`, `__pycache__`, `.coderag_index`.
   - Filters out binary/lock/asset extensions and files > 1 MB.
   - Maps file extension -> language string (e.g. `.py` -> `"python"`).

2. CHUNK ON AST BOUNDARIES (coderag/ingest/chunker.py)
   - Loads tree-sitter grammar via `load_grammar(language)`.
   - If language has a `PRECISE_LANGS` spec and grammar:
     * Parses source bytes with `tree_sitter.Parser`.
     * Walks AST nodes: emits `function`, `method` (qualified as `Class.method`), and `class` chunks.
     * Inserts a `module` chunk (top lines/imports) at index 0.
   - Otherwise: falls back to `_window_chunks` (60-line windows, 10-line overlap).
   - Builds `context_header` (`"File: <rel> | <Type>: <symbol>"`) and `embed_text = header + "\n\n" + code`.

3. EMBED & INDEX (coderag/index/store.py)
   - `CodeIndex.add_chunks(chunks, batch_size=256)`:
     * Encodes `chunk.embed_text` in batches using `Embedder.embed_docs()` (L2-normalized vectors).
     * Stores vectors + chunks in `VectorStore` (or `HNSWStore`).
   - `CodeIndex.build_bm25()`:
     * Tokenizes each `chunk.embed_text` using `tokenize_code()` (splitting camelCase & snake_case).
     * Builds `BM25Okapi` index.

4. BUILD CODE GRAPH (coderag/graph/code_graph.py)
   - Scans `module` chunks for import statements (`import ...` / `from ... import ...` / JS `require`).
   - Resolves imported module paths against the indexed file set.
   - Registers directed edges `(source_file, target_file, "import")` in `CodeGraph`.

5. PERSIST TO DISK (coderag/index/store.py & coderag/incremental.py)
   - Writes `.coderag_index/vectors.pkl` and `.coderag_index/bm25.pkl`.
   - Can also save `manifest.json` mapping relative file paths to SHA-256 hashes for incremental updates.
```

---

### Phase B: Query-Time Pipeline (Step by Step)

When a user or agent submits a question (via `coderag query`, `coderag search`, Python API, or MCP):

```
Query: "How does the rate limiter decide when to block a request?"
  |
  v
1. QUERY ROUTING & REPAIR (coderag/retrieve/routing.py)
   - `repair_query(query)` strips whitespace and trailing `?`.
   - `classify_query(query)` checks for CamelCase/backticked identifiers or short queries:
     * `"lookup"` -> identifier-heavy query (benefits from stronger BM25 lexical signal).
     * `"hybrid"` -> conceptual/prose query (balanced dense + BM25).
  |
  v
2. PARALLEL CANDIDATE RETRIEVAL (coderag/retrieve/retriever.py)
   - Dense Search:
     * `Embedder.embed_query(query)` -> normalized query vector `q_vec`.
     * `VectorStore.search(q_vec, k=2*k)` -> cosine similarity `vectors @ q_vec`, top `2k`.
   - Lexical Search:
     * `BM25Index.search(query, k=2*k)` -> `tokenize_code(query)` scored with `BM25Okapi`, top `2k`.
  |
  v
3. RECIPROCAL RANK FUSION (coderag/retrieve/retriever.py -> rrf_fuse)
   - Fuses dense and BM25 lists purely by rank (k = 60):
       score(chunk) = alpha * (1 / (60 + rank_dense + 1))
                    + (1 - alpha) * (1 / (60 + rank_bm25 + 1))
   - Returns top-k fused `(Chunk, score)` pairs.
  |
  v
4. GRAPH AUGMENTATION (coderag/graph/code_graph.py)
   - Takes the file paths of top retrieved chunks as seed nodes.
   - Runs `CodeGraph.personalized_pagerank(seeds, alpha=0.85, iters=20)`:
       PR(v) = (1 - alpha) * personalize(v) + alpha * sum_{u -> v} (PR(u) / out_degree(u))
   - Surfaces chunks from structurally connected files (e.g. imported helpers) that didn't
     score high on direct text similarity alone.
  |
  v
5. OPTIONAL RERANKING (coderag/retrieve/rerank.py)
   - `LLMReranker.rerank(query, chunks, k)`:
     * Formats all candidate headers + snippets `[0]..[N-1]` into a single prompt.
     * Asks the LLM to return a comma-separated relevance ordering.
     * Reorders candidates listwise; falls back safely to RRF order on any error.
  |
  v
6. CONTEXT ASSEMBLY & GENERATION (coderag/generate/generator.py)
   - `_trim_to_budget(chunks, CONTEXT_BUDGET_TOKENS)` ensures the prompt stays within token limits.
   - `build_user_prompt(query, trimmed)` formats each chunk as:
       [1] `path/to/file.py` (lines 42-78)
       ```
       ...code...
       ```
   - `LLM.complete(prompt, system=SYSTEM_PROMPT)` generates a concise answer with `[n]` citations,
     or abstains if the snippets don't contain the answer.
  |
  v
7. FAITHFULNESS VERIFICATION (coderag/verify/faithfulness.py)
   - `check_faithfulness(answer, chunks, llm)` sends the answer + cited snippets to an LLM-as-judge.
   - Judge labels each claim `SUPPORTED:` or `UNSUPPORTED:`.
   - Computes `score = supported / total` and returns:
       {"answer": "...", "chunks": [...], "model": "...", "faithfulness": {...}}
```

---

### Phase C: Incremental Reindex Flow

Instead of re-embedding an entire repository after small edits:

1. `load_manifest(index_dir)` reads `{file_path: sha256_prefix}` from `manifest.json`.
2. `changed_files(repo_root, manifest, all_files)` hashes current files and returns `(to_add, to_delete)`:
   - Files whose hash differs or that are new -> `to_add`.
   - Files present in `manifest` but missing from disk -> `to_delete`.
3. Only `to_add` files are re-chunked and re-embedded; `to_delete` entries are pruned; `manifest.json` is updated.

---

### Phase D: MCP Agent Tool Flow

When connected to an AI coding agent (Claude Code, Cursor, Claude Desktop):

```
Agent Host (Cursor / Claude Code)
   |
   |---> Tool Call: search_code(query="rate limiter", k=10)
   |        -> Loads CodeIndex from CODERAG_INDEX_DIR
   |        -> Runs HybridRetriever.retrieve(query, k)
   |        -> Returns JSON list: [{file, lines, code, score}, ...] (no LLM call, zero API cost)
   |
   |---> Tool Call: answer_question(query="How does rate limiting work?")
            -> Loads CodeIndex + build_llm()
            -> Runs HybridRetriever -> Generator.generate()
            -> Returns {answer, chunks, model}
```

---

## Core Technical Concepts

### 1. The Chunk Data Model

Defined in `coderag/schema.py`, `Chunk` is the single source of truth across ingestion, indexing, retrieval, citations, and evaluation:

```python
@dataclass
class Chunk:
    id: str                      # sha1(f"{file_path}:{start_line}-{end_line}")[:16]
    repo: str                    # Repository identifier/root
    file_path: str               # Relative path (doubles as citation anchor)
    language: str                # Detected programming language
    symbol_name: str | None      # Qualified name, e.g. "Router.dispatch"
    symbol_type: str             # "function" | "method" | "class" | "module" | "window"
    start_line: int              # 1-indexed, inclusive
    end_line: int                # 1-indexed, inclusive
    code: str                    # Raw source code span
    context_header: str          # "File: path/to/file.py | Function: foo"
    embed_text: str              # context_header + "\n\n" + code
    git_sha: str = ""            # Commit SHA for staleness tracking
    score: float = 0.0           # Retrieval score at query time
    metadata: dict = field(default_factory=dict)
```

### 2. AST-Boundary Chunking

Why `context_header + "\n\n" + code`?
A method named `dispatch` or `validate` has ambiguous semantics in isolation. Prepending `"File: router.py | Method: Router.dispatch"` anchors the embedding vector to its module and parent class, improving both semantic retrieval and human readability.

### 3. Hybrid Search & Reciprocal Rank Fusion (RRF)

Dense cosine similarity scores (`[-1, 1]`) and BM25 scores (`[0, inf)`) cannot be directly summed without fragile normalization. RRF fuses by rank:

$$\text{RRF}(d) = \frac{\alpha}{60 + \text{rank}_{\text{dense}}(d) + 1} + \frac{1 - \alpha}{60 + \text{rank}_{\text{bm25}}(d) + 1}$$

- Default `alpha = 0.7` (weights semantic similarity at 70% and lexical BM25 at 30%).
- Chunks appearing near the top of *both* lists naturally rise to the top.

### 4. Code Dependency Graph & Personalized PageRank

`CodeGraph` builds a directed graph of file-level dependencies (`import` edges) and runs Personalized PageRank seeded on the top retrieved files:

$$\text{PR}(v) = (1 - \alpha) \cdot p(v) + \alpha \sum_{u \to v} \frac{\text{PR}(u)}{\text{out\_degree}(u)}$$

where $p(v) = \frac{1}{|S|}$ for seed files $v \in S$ and $0$ otherwise ($\alpha = 0.85$, 20 iterations).

### 5. Listwise LLM Reranking

Pairwise cross-encoders trained on web text (MS MARCO) score `(query, chunk)` pairs independently and often underperform on code. `LLMReranker` passes the full candidate list to the LLM in one prompt so it can reason comparatively across definitions, callers, and helpers.

### 6. Grounded Generation, Citations & Abstain Path

`SYSTEM_PROMPT` in `coderag/generate/prompts.py` enforces:
1. Every claim must cite a snippet (`[1]`, `[2]`, ...).
2. If snippets do not contain the answer, output the exact abstain message:
   `"The indexed sources don't cover this -- I cannot answer without seeing the relevant code."`
3. Never invent symbol names or behaviors absent from the context.

### 7. RAGAS-Style Faithfulness Verification

`check_faithfulness()` extracts claims against cited sources via an LLM-as-judge and computes:

$$\text{Faithfulness} = \frac{\text{Number of SUPPORTED claims}}{\text{Total claims}}$$

---

## API & CLI Reference

### CLI Commands

Entrypoint: `coderag` (or `python -m coderag`)

| Command | Description | Example |
|---|---|---|
| `coderag index <path>` | Discover, chunk, embed, build BM25, and save index | `coderag index .` |
| `coderag query "<question>" [-k N]` | Retrieve top-k chunks and generate a cited answer | `coderag query "How does chunking work?" -k 10` |
| `coderag search "<query>" [-k N] [-v]` | Pure retrieval (no LLM call); prints ranked file:lines | `coderag search "rrf_fuse" -k 5 -v` |

### Python SDK / API Flow

```python
from pathlib import Path
from coderag.ingest.discovery import discover_files
from coderag.ingest.chunker import chunk_file
from coderag.embed.embedder import Embedder
from coderag.index.store import CodeIndex
from coderag.graph.code_graph import CodeGraph
from coderag.retrieve.retriever import HybridRetriever
from coderag.retrieve.rerank import LLMReranker
from coderag.generate.generator import Generator
from coderag.verify.faithfulness import check_faithfulness
from coderag.llm.deps import build_llm

# 1. Index a repository
repo = Path(".")
index = CodeIndex(embedder=Embedder())
chunks = []
for fp, lang in discover_files(repo):
    chunks.extend(chunk_file(fp, repo, lang, repo=str(repo)))

index.add_chunks(chunks)
index.build_bm25()
index.save(Path(".coderag_index"))

# 2. Build dependency graph
graph = CodeGraph()
graph.build_from_chunks(chunks, repo_root=str(repo))

# 3. Retrieve + Rerank
retriever = HybridRetriever(index, alpha=0.7)
candidates = retriever.retrieve("How does RRF fusion work?", k=15)

llm = build_llm()
reranker = LLMReranker(llm=llm)
top_chunks = [c for c, _ in reranker.rerank("How does RRF fusion work?", [c for c, _ in candidates], k=8)]

# 4. Generate + Verify
gen = Generator(llm)
response = gen.generate("How does RRF fusion work?", top_chunks)
faithfulness = check_faithfulness(response["answer"], response["chunks"], llm)

print(response["answer"])
print("Faithfulness:", faithfulness["score"])
```

### MCP Server Tools

Run the server:
```bash
pip install -e '.[mcp]'
CODERAG_INDEX_DIR=.coderag_index python -m coderag.mcp_server
```

Exposed functions in `coderag/mcp_server.py`:
- `search_code(query: str, k: int = 10) -> list[dict]` — returns `[{file, lines, code, score}]`.
- `answer_question(query: str) -> dict` — returns `{answer, chunks, model}`.

---

## Configuration Reference

Copy `.env.example` to `.env` and configure any of the following environment variables (read in `coderag/config.py`):

| Variable | Default | Description |
|---|---|---|
| `CODERAG_LLM_PROVIDER` | `anthropic` | LLM backend: `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | `""` | API key for Anthropic Claude |
| `OPENAI_API_KEY` | `""` | API key for OpenAI or OpenAI-compatible endpoints |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Custom base URL (OpenRouter, Groq, Ollama, vLLM, etc.) |
| `CODERAG_MODEL` | `claude-3-5-sonnet-20241022` | Model identifier for the selected provider |
| `CODERAG_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model name |
| `CODERAG_EMBED_TRUST_REMOTE_CODE` | `0` | Set to `1` for models with custom code (e.g. CodeRankEmbed) |
| `CODERAG_EMBED_PREFIX_QUERY` | `""` | Optional prefix prepended to query strings |
| `CODERAG_EMBED_PREFIX_DOC` | `""` | Optional prefix prepended to document chunks |
| `CODERAG_VECTOR_BACKEND` | `exact` | `exact` (numpy matmul) or `hnsw` (requires `hnswlib`) |
| `CODERAG_INDEX_DIR` | `.coderag_index` | Directory for persisted index artifacts |
| `CODERAG_MAX_CHUNK_TOKENS` | `800` | Token threshold per chunk |
| `CODERAG_CONTEXT_BUDGET_TOKENS` | `6000` | Max source tokens passed into generation prompt |
| `CODERAG_HYBRID_ALPHA` | `0.7` | Dense vs BM25 weight in RRF (`0.0` = BM25 only, `1.0` = Dense only) |
| `CODERAG_DROP_NEGATIVE_RERANK` | `1` | Filter out negative-scored reranked chunks |
| `CODERAG_DEDUP_SOURCES` | `1` | Deduplicate retrieved chunks by ID |
| `CODERAG_MERGE_ADJACENT_SOURCES` | `1` | Merge contiguous chunks from the same file |
| `CODERAG_COMPACT_SOURCE_CODE` | `1` | Compact irrelevant lines in oversized chunks |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/Naman-the-Ace/CodeAtlas.git
cd CodeAtlas

# Core install
pip install -e .

# Recommended extras
pip install -e '.[dev,langs]'   # pytest, ruff, tree-sitter grammars (~165 languages)
pip install -e '.[openai]'      # OpenAI-compatible LLM endpoints
pip install -e '.[mcp]'         # MCP server support
pip install -e '.[ann]'         # hnswlib for large-scale ANN search
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Add ANTHROPIC_API_KEY=... or configure CODERAG_LLM_PROVIDER=openai
```

### 3. Index & Query

```bash
# Index the current repository
coderag index .

# Pure semantic + lexical search (no API key needed)
coderag search "HybridRetriever" -k 5 -v

# Full grounded Q&A with citations
coderag query "How does CodeAtlas combine dense and BM25 search?"
```

---

## Language Support

- **Precise AST Specs** (`coderag/ingest/languages.py`): Python, JavaScript, TypeScript, Go, Rust, Java (plus extensible `LangSpec` definitions for C, C++, C#, Ruby, PHP, Kotlin, Scala, Swift, Lua, Bash, Perl, Objective-C).
- **Generic Tree-Sitter Coverage**: Install `coderag[langs]` (`tree-sitter-language-pack`) for ~165 grammars.
- **Line-Window Fallback**: Any file without a loaded grammar is safely chunked into overlapping 60-line windows so no file is silently skipped.

---

## Evaluation Harness

CodeAtlas includes an empirical evaluation suite in `coderag/eval/`:

- **Retrieval Metrics** (`metrics.py`): `recall_at_k`, `precision_at_k`, `reciprocal_rank` (MRR), `ndcg_at_k`.
- **Statistical Rigor** (`bootstrap.py`):
  - `bootstrap_ci(values, n_resamples=1000, ci=0.95)` computes 95% confidence intervals.
  - `paired_bootstrap_pvalue(a, b, n_resamples=10000)` tests whether a pipeline change is statistically significant vs. baseline.
- **Generation Metrics** (`gen_metrics.py`): `citation_precision` and `citation_recall` against `relevant_files`.
- **Golden Set & Ablations**: `data/golden_questions.jsonl` + `scripts/exp_levers.py` to sweep RRF `alpha` values.

---

## Development & Testing

All tests run locally with a deterministic `StubEmbedder` (`tests/conftest.py`) — **no GPU, torch download, or LLM API key required**:

```bash
# Run full test suite
pytest

# Run with coverage
pytest --cov=coderag --cov-report=term-missing

# Lint (pyflakes + flake8-bugbear)
ruff check coderag tests scripts
```

CI runs automatically on Python `3.11` and `3.12` via `.github/workflows/tests.yml`.

---

## Roadmap

- [x] AST-boundary chunking with tree-sitter + window fallback
- [x] Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion
- [x] Dependency graph + Personalized PageRank augmentation
- [x] Listwise LLM reranker + RAGAS-style faithfulness verification
- [x] Pluggable exact & HNSW vector backends
- [x] Incremental content-hash reindexing
- [x] MCP server (`search_code`, `answer_question`)
- [ ] Structured observability (OpenTelemetry / Prometheus metrics)
- [ ] FastAPI / ASGI serving layer with auth & healthchecks
- [ ] Multi-repository cross-graph indexing

---

## License

MIT / Non-commercial attribution — authored by **Naman Agrawal** (August–October 2026).
