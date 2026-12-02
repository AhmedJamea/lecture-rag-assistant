from src.config import(
    BATCH_SIZE,
    BM25_INDEX_PATH,
    CHROMA_PATH,
    CHUNKS_FILE_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME
)
from src.ingestion.embedder import Encoder
from src.ingestion.indexer import VectorAndKeywordIndexer
from src.ingestion.loader import load_and_chunk_pdfs
from pathlib import Path

def main():
    papers_dir = Path("data/raw_pdfs")
    chunks = load_and_chunk_pdfs(papers_dir)
    encoder = Encoder(EMBEDDING_MODEL_NAME,BATCH_SIZE)
    texts = [c["text"] for c in chunks]
    embeddings = encoder.text_embedding(texts)
    indexer = VectorAndKeywordIndexer(
        chroma_path=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
        bm25_path=BM25_INDEX_PATH,
    )
    indexer.buildAll(chunks,embeddings)

if __name__ =="__main__":
    main()
    