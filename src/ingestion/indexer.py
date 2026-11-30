import pickle
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi


def tokenize(text:str)->list[str]:
    return re.findall(r"\w+",text.lower())

class VectorAndKeywordIndexer:
    def __init__(self,chroma_path,collection_name,bm25_path):
        self.bm25_path = Path(bm25_path)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        self.client=chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def indexer_vector(self,chunks,embeddings):
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        self.collection.upsert(
            ids = ids,
            embeddings = embeddings,
            metadatas =metadatas,
            documents=documents
        )

    def index_bm25(self,chunks):
        tokenized = [tokenize(c["text"]) for c in chunks]
        bm25 = BM25Okapi(tokenized)
        payload = {
            "bm25":bm25,
            "chunks":chunks
        }
        with open(self.bm25_path, "wb") as f:
            pickle.dump(payload, f)

    def buildAll(self,chunks,embeddings):
        self.indexer_vector(chunks,embeddings)
        self.index_bm25(chunks)
