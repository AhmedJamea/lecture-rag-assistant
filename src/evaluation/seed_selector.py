from __future__ import annotations

import random
from typing import Any

from src.ingestion.indexer import VectorAndKeywordIndexer


def select_random_seed_chunks(
    indexer: VectorAndKeywordIndexer,
    n_seeds: int,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Select distinct seed chunks uniformly from the existing Chroma collection."""
    total = indexer.collection.count()
    if total == 0:
        raise RuntimeError(
            "The Chroma collection is empty. Run your ingestion pipeline first."
        )
    if n_seeds <= 0:
        raise ValueError("n_seeds must be greater than zero")

    records = indexer.collection.get(
        include=["documents", "metadatas", "embeddings"]
    )
    ids = records.get("ids") or []
    documents = records.get("documents") or []
    metadatas = records.get("metadatas") or []
    embeddings = records.get("embeddings")

    if not ids or embeddings is None:
        raise RuntimeError("Chroma did not return chunk IDs and embeddings.")

    count = min(n_seeds, len(ids))
    rng = random.Random(random_seed)
    selected_indices = rng.sample(range(len(ids)), count)

    seeds = []
    for index in selected_indices:
        embedding = embeddings[index]
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()

        seeds.append(
            {
                "chunk_id": ids[index],
                "text": documents[index] or "",
                "metadata": metadatas[index] or {},
                "embedding": embedding,
            }
        )
    return seeds


def find_similar_chunks(
    indexer: VectorAndKeywordIndexer,
    seed: dict[str, Any],
    candidate_k: int = 20,
) -> list[dict[str, Any]]:
    """
    Retrieve candidate_k nearest chunks for a seed.
    candidate_k includes the seed itself when Chroma returns it.
    """
    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero")

    collection_size = indexer.collection.count()
    if collection_size == 0:
        return []

    results = indexer.collection.query(
        query_embeddings=[seed["embedding"]],
        n_results=min(candidate_k, collection_size),
        include=["documents", "metadatas", "distances"],
    )

    candidates = []
    result_ids = results.get("ids", [[]])[0]
    result_docs = results.get("documents", [[]])[0]
    result_metas = results.get("metadatas", [[]])[0]
    result_distances = results.get("distances", [[]])[0]

    for chunk_id, document, metadata, distance in zip(
        result_ids, result_docs, result_metas, result_distances
    ):
        candidates.append(
            {
                "chunk_id": chunk_id,
                "text": document or "",
                "metadata": metadata or {},
                "distance": float(distance),
                "similarity": 1.0 - float(distance),
            }
        )

    # Chroma normally returns the seed itself at rank 1. Ensure it is present
    # even if backend tie behavior or collection configuration omits it.
    if not any(c["chunk_id"] == seed["chunk_id"] for c in candidates):
        candidates.insert(
            0,
            {
                "chunk_id": seed["chunk_id"],
                "text": seed["text"],
                "metadata": seed["metadata"],
                "distance": 0.0,
                "similarity": 1.0,
            },
        )
        candidates = candidates[:candidate_k]

    return candidates
