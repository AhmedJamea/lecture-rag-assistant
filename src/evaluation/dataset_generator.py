from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.evaluation.question_generator import EvaluationQuestionGenerator
from src.evaluation.seed_selector import (
    find_similar_chunks,
    select_random_seed_chunks,
)
from src.ingestion.indexer import VectorAndKeywordIndexer



def generate_evaluation_dataset(
    indexer: VectorAndKeywordIndexer,
    question_generator: EvaluationQuestionGenerator,
    n_seeds: int = 30,
    candidate_k: int = 20,
    random_seed: int = 42,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:

    seeds = select_random_seed_chunks(
        indexer=indexer,
        n_seeds=n_seeds,
        random_seed=random_seed,
    )

    # Load previously completed questions if available.
    dataset = []

    if output_path is not None and output_path.exists():
        dataset = json.loads(
            output_path.read_text(encoding="utf-8")
        )

    completed_seed_ids = {
        item["seed_chunk_id"] for item in dataset
    }

    for position, seed in enumerate(seeds, start=1):

        if seed["chunk_id"] in completed_seed_ids:
            print(
                f"[{position}/{len(seeds)}] "
                f"Skipping completed seed {seed['chunk_id']}",
                flush=True,
            )
            continue

        print(
            f"[{position}/{len(seeds)}] "
            f"Generating question from seed {seed['chunk_id']}...",
            flush=True,
        )

        candidates = find_similar_chunks(
            indexer=indexer,
            seed=seed,
            candidate_k=candidate_k,
        )

        generated = question_generator.generate(
            seed_chunk_id=seed["chunk_id"],
            candidates=candidates,
        )

        dataset.append({
            "query_id": f"q_{position:04d}",
            "seed_chunk_id": seed["chunk_id"],
            "question": generated["question"],
            "relevant_chunk_ids": generated["relevant_chunk_ids"],
            "reasoning": generated["reasoning"],
            "candidate_chunk_ids": [
                c["chunk_id"] for c in candidates
            ],
            "candidates": [
                {
                    "chunk_id": c["chunk_id"],
                    "text": c["text"],
                    "metadata": c["metadata"],
                    "distance": c["distance"],
                    "similarity": c["similarity"],
                }
                for c in candidates
            ],
        })

        # Save immediately after each successful question.
        if output_path is not None:
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path.write_text(
                json.dumps(
                    dataset,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            print(
                f"Checkpoint saved: {len(dataset)} questions",
                flush=True,
            )

    print(f"Total evaluation questions: {len(dataset)}")

    return dataset

