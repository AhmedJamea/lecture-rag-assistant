from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ranx import Qrels, Run, evaluate


METHODS = ("semantic", "keyword", "hybrid")


def build_qrels(dataset: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        item["query_id"]: {
            chunk_id: 1 for chunk_id in item["relevant_chunk_ids"]
        }
        for item in dataset
    }


def build_runs(
    retrieval_results: dict[str, dict[str, list[dict[str, Any]]]]
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Convert retrieval output to ranx runs.
    Scores are used for ranking; higher scores must mean better rank.
    """
    runs: dict[str, dict[str, dict[str, float]]] = {
        method: {} for method in METHODS
    }

    for query_id, method_results in retrieval_results.items():
        for method in METHODS:
            ranked_chunks = method_results.get(method, [])
            scores: dict[str, float] = {}

            for rank, chunk in enumerate(ranked_chunks, start=1):
                chunk_id = chunk["chunk_id"]

                if "rrf_score" in chunk:
                    score = float(chunk["rrf_score"])
                elif "distance" in chunk:
                    # Chroma cosine distance is lower-is-better.
                    score = -float(chunk["distance"])
                else:
                    score = float(chunk.get("score", 0.0))

                # Avoid duplicate IDs in a run.
                if chunk_id not in scores:
                    scores[chunk_id] = score

            runs[method][query_id] = scores

    return runs


def evaluate_and_save(
    dataset: list[dict[str, Any]],
    retrieval_results: dict[str, dict[str, list[dict[str, Any]]]],
    top_k: int,
    output_dir: Path,
) -> dict[str, dict[str, float]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    qrels_dict = build_qrels(dataset)
    runs_dict = build_runs(retrieval_results)

    metrics = [
        f"precision@{top_k}",
        f"recall@{top_k}",
        f"map@{top_k}",
        f"mrr@{top_k}",
        f"hit_rate@{top_k}",
    ]

    qrels = Qrels(qrels_dict)
    summary: dict[str, dict[str, float]] = {}

    for method, run_data in runs_dict.items():
        run = Run(run_data, name=method)
        values = evaluate(qrels, run, metrics)
        summary[method] = {
            metric: float(value) for metric, value in values.items()
        }

    (output_dir / "qrels.json").write_text(
        json.dumps(qrels_dict, indent=2),
        encoding="utf-8",
    )
    (output_dir / "runs.json").write_text(
        json.dumps(runs_dict, indent=2),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", *metrics])
        for method in METHODS:
            writer.writerow(
                [method, *[summary[method].get(metric, 0.0) for metric in metrics]]
            )

    return summary
