from src.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    BM25_INDEX_PATH,
)

from src.ingestion.indexer import VectorAndKeywordIndexer


def main():
    indexer = VectorAndKeywordIndexer(
        chroma_path=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
        bm25_path=BM25_INDEX_PATH,
    )

    query = "What is hybrid search?"

    results = indexer.search_bm25(
        query=query,
        top_k=5
    )

    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} chunks")

    for rank, result in enumerate(results, start=1):
        print(f"\n========== Rank {rank} ==========")
        print("Chunk ID:", result["chunk_id"])
        print("BM25 Score:", result["score"])
        print("Source:", result["metadata"]["source_file"])
        print("Page:", result["metadata"]["page_number"])
        print("Text:", result["text"][:300])


if __name__ == "__main__":
    main()
