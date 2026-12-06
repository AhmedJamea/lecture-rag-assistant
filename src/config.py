from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

# CHUNKS_FILE_PATH = DATA_DIR / "dummy_chunks.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-3.5-flash"
BATCH_SIZE = 32

CHROMA_PATH = str(VECTOR_STORE_DIR / "chroma_db")
COLLECTION_NAME = "rag_documents"
BM25_INDEX_PATH = VECTOR_STORE_DIR / "bm25_index.pkl"
