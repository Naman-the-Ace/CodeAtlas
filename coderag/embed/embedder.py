"""sentence-transformers embedder with prefix support."""
from __future__ import annotations
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 query_prefix: str = "", doc_prefix: str = "", trust_remote_code: bool = False):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self._model = None
        self._trust = trust_remote_code

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, trust_remote_code=self._trust)
            logger.info("Loaded embedding model: %s", self.model_name)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        self._load()
        prefixed = [f"{self.doc_prefix}{t}" if self.doc_prefix else t for t in texts]
        return self._model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        self._load()
        t = f"{self.query_prefix}{text}" if self.query_prefix else text
        return self._model.encode([t], normalize_embeddings=True, show_progress_bar=False)[0]