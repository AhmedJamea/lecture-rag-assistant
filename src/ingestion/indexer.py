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

         # BM25 retrieval state
        self.bm25 = None
        self.bm25_chunks = None

    def indexer_vector(self,chunks,embeddings,batch_size: int = 100):
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        for i in range (0,len(ids),batch_size):
            self.collection.upsert(
                ids = ids[i : i + batch_size],
                embeddings = embeddings[i : i + batch_size],
                metadatas =metadatas[i : i + batch_size],
                documents=documents[i : i + batch_size]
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

        # update the cached retrieval state after changeing them
        self.bm25 = None
        self.bm25_chunks = None


    def buildAll(self,chunks,embeddings):
        self.indexer_vector(chunks,embeddings)
        self.index_bm25(chunks)


    # load the saved model and chunks
    def load_bm25(self):
        if self.bm25 is not None:
            return

        if not self.bm25_path.exists():
            raise FileNotFoundError(
                f"BM25 index not found: {self.bm25_path}. "
                "Run ingestion first."
            )

        with open(self.bm25_path, "rb") as f:
            payload = pickle.load(f)

        self.bm25 = payload["bm25"]
        self.bm25_chunks = payload["chunks"]

    #keyword search
    def search_bm25(self, query, top_k=20):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        self.load_bm25()

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        retrieved_chunks = []

        for idx in ranked_indices:
            score = float(scores[idx])

            if score <= 0:
                continue

            chunk = self.bm25_chunks[idx]

            retrieved_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": score
            })

            if len(retrieved_chunks) == top_k:
                break

        return retrieved_chunks


    # semanitc search
    def search_vector(self, query_embedding, top_k=20):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        collection_size = self.collection.count()

        if collection_size == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection_size),
            include=["documents", "metadatas", "distances"]
        )

        retrieved_chunks = []

        for i, chunk_id in enumerate(results["ids"][0]):
            retrieved_chunks.append({
                "chunk_id": chunk_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks


