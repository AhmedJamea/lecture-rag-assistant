
from src.ingestion.embedder import Encoder
from src.ingestion.indexer import VectorAndKeywordIndexer
from src.retrieval.reciprocal_rank_fusion import reciprocal_rank_fusion


class HybridRetriever:
    def __init__(
        self,
        encoder: Encoder,
        indexer: VectorAndKeywordIndexer
    ):
        self.encoder = encoder
        self.indexer = indexer

    def retrieve(self, query: str, top_k: int = 5, candidate_k: int = 20):

        query_embedding = self.encoder.text_embedding([query])[0]

        semantic_results = self.indexer.search_vector(
            query_embedding=query_embedding,
            top_k=candidate_k
        )

        keyword_results = self.indexer.search_bm25(
            query=query,
            top_k=candidate_k
        )

        hybrid_results = reciprocal_rank_fusion(
            result_lists=[semantic_results, keyword_results],
            top_k=top_k
        )

        return hybrid_results
