from __future__ import annotations

from typing import Any

from src.ingestion.embedder import Encoder
from src.ingestion.indexer import VectorAndKeywordIndexer
from src.retrieval.hybrid_retriever import HybridRetriever


class RetrievalEvaluator:
    """Run the same question through semantic, BM25, and hybrid retrieval."""

    def __init__(
        self,
        encoder: Encoder,
        indexer: VectorAndKeywordIndexer,
        top_k: int = 5,
        candidate_k: int = 20,
    ):
        self.encoder = encoder
        self.indexer = indexer
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.hybrid_retriever = HybridRetriever(encoder, indexer)

    def retrieve_all(self, question: str) -> dict[str, list[dict[str, Any]]]:
        query_embedding = self.encoder.text_embedding([question])[0]

        semantic = self.indexer.search_vector(
            query_embedding=query_embedding,
            top_k=self.top_k,
        )
        keyword = self.indexer.search_bm25(
            query=question,
            top_k=self.top_k,
        )
        hybrid = self.hybrid_retriever.retrieve(
            query=question,
            top_k=self.top_k,
            candidate_k=self.candidate_k,
        )

        return {
            "semantic": semantic,
            "keyword": keyword,
            "hybrid": hybrid,
        }
