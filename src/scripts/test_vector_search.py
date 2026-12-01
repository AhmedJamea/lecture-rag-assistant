
from src.config import (
    BATCH_SIZE,
    CHROMA_PATH,
    COLLECTION_NAME,
    BM25_INDEX_PATH,
    EMBEDDING_MODEL_NAME,
)
from src.ingestion.embedder import Encoder
from src.ingestion.indexer import VectorAndKeywordIndexer


def main():
    encoder = Encoder(
        model_name=EMBEDDING_MODEL_NAME,
        batch_size=BATCH_SIZE
    )

    indexer = VectorAndKeywordIndexer(
        chroma_path=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
        bm25_path=BM25_INDEX_PATH
    )

    query = "What is hybrid search?"

    query_embedding = encoder.text_embedding([query])[0]

    results = indexer.search_vector(
        query_embedding=query_embedding,
        top_k=5
    )

    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} chunks")

    for rank, result in enumerate(results, start=1):
        print(f"\n========== Rank {rank} ==========")
        print("Chunk ID:", result["chunk_id"])
        print("Distance:", result["distance"])
        print("Source:", result["metadata"]["source_file"])
        print("Page:", result["metadata"]["page_number"])
        print("Text:", result["text"][:300])


if __name__ == "__main__":
    main()
