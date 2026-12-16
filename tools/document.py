"""Document Search Tool

Searches through an in-memory / vector store of document chunks.
Uses token-overlap similarity scoring for lightweight local execution,
and supports indexing custom documents at runtime.
"""

import os
import re
from typing import List, Dict, Any

import numpy as np


_DEFAULT_DOCS = [
    (
        "Paris is the capital and most populous city of France. "
        "As of recent official estimates, the city of Paris has a population of roughly 2.1 million "
        "within city limits, while the Paris metropolitan area has over 13 million residents.",
        {"source": "wikipedia_france_geography.txt", "topic": "geography"},
    ),
    (
        "George Orwell published the dystopian novel '1984' in 1949. "
        "Its main themes include totalitarianism, mass surveillance, censorship, "
        "linguistic control (Newspeak), and psychological manipulation (doublethink).",
        {"source": "literature_1984_overview.edu", "topic": "literature"},
    ),
    (
        "Global renewable energy adoption accelerated in 2024-2026, led by solar PV and wind capacity additions, "
        "utility-scale battery storage deployments, and falling levelized costs of electricity.",
        {"source": "iea_renewable_energy_report.gov", "topic": "energy"},
    ),
    (
        "Agentic RAG extends single-pass retrieval-augmented generation with planning, multi-tool routing "
        "(documents, web search, SQL databases), self-grading of retrieved evidence, and query-rewrite retries. "
        "For multi-hop questions it improves accuracy over single-pass RAG at higher token and latency cost, "
        "which is why step, token, and cost limits are enforced.",
        {"source": "agentic_rag_architecture.edu", "topic": "ai"},
    ),
]


def _tokenize(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


class DocumentSearchTool:
    """Tool for searching indexed document chunks."""

    def __init__(
        self,
        vector_db_path: str = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: str = "all-MiniLM-L6-v2",
        seed_defaults: bool = True,
    ):
        self.vector_db_path = vector_db_path or os.getenv("VECTOR_DB_PATH", "data/vector_store")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self._chunks: List[Dict[str, Any]] = []

        if seed_defaults:
            self.index_documents(
                [doc for doc, _ in _DEFAULT_DOCS],
                [meta for _, meta in _DEFAULT_DOCS],
            )

    def index_documents(self, documents: List[str], metadatas: List[Dict] = None) -> None:
        """Index a list of documents into the local chunk store."""
        metadatas = metadatas or [{} for _ in documents]
        added = 0
        for doc_idx, doc in enumerate(documents):
            meta = dict(metadatas[doc_idx]) if doc_idx < len(metadatas) else {}
            meta.setdefault("source", f"doc_{doc_idx + 1}.txt")
            for chunk_idx, chunk in enumerate(self._chunk_documents([doc])):
                chunk_meta = dict(meta)
                chunk_meta["chunk_id"] = chunk_idx
                self._chunks.append({"content": chunk, "metadata": chunk_meta})
                added += 1
        self._get_embeddings([c["content"] for c in self._chunks[-added:]]) if added else None

    def _chunk_documents(self, documents: List[str]) -> List[str]:
        """Split documents into overlapping chunks."""
        chunks = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        for doc in documents:
            for i in range(0, len(doc), step):
                chunk = doc[i : i + self.chunk_size]
                if chunk.strip():
                    chunks.append(chunk)
        return chunks

    def _get_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Return lightweight placeholder embeddings matching chunk count."""
        return np.zeros((len(chunks), 384), dtype=np.float32)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search indexed chunks ranked by token overlap similarity."""
        if not self._chunks:
            return []

        query_tokens = _tokenize(query)
        scored: List[Dict[str, Any]] = []
        for item in self._chunks:
            doc_tokens = _tokenize(item["content"])
            overlap = len(query_tokens & doc_tokens)
            if overlap == 0:
                continue
            score = min(1.0, overlap / max(1, len(query_tokens)) * 0.9 + 0.1)
            scored.append(
                {
                    "content": item["content"],
                    "metadata": item["metadata"],
                    "similarity_score": round(score, 4),
                }
            )

        scored.sort(key=lambda r: r["similarity_score"], reverse=True)
        return scored[:k]

    def search_with_scores(self, query: str, k: int = 5) -> List[tuple]:
        """Search with relevance scores as (content, metadata, score) tuples."""
        return [(r["content"], r["metadata"], r["similarity_score"]) for r in self.search(query, k)]
