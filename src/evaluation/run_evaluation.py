from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.config import (
    BATCH_SIZE,
    BM25_INDEX_PATH,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
)
from src.evaluation.dataset_generator import generate_evaluation_dataset
from src.evaluation.metrics_evaluator import evaluate_and_save
from src.evaluation.question_generator import EvaluationQuestionGenerator
from src.evaluation.retrieval_evaluator import RetrievalEvaluator
from src.ingestion.embedder import Encoder
from src.ingestion.indexer import VectorAndKeywordIndexer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
load_dotenv(PROJECT_ROOT / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a RAG evaluation dataset and compare retrieval methods."
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--dataset-only",
        action="store_true",
        help="Generate the evaluation dataset without running retrieval metrics.",
    )
    parser.add_argument(
        "--reuse-dataset",
        action="store_true",
        help="Reuse data/evaluation/evaluation_dataset.json instead of calling Gemini.",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {path}. "
            "Run without --reuse-dataset first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    if args.seeds <= 0 or args.candidate_k <= 0 or args.top_k <= 0:
        raise ValueError("--seeds, --candidate-k, and --top-k must be positive.")

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = EVALUATION_DIR / "evaluation_dataset.json"

    indexer = VectorAndKeywordIndexer(
        chroma_path=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
        bm25_path=BM25_INDEX_PATH,
    )

    if args.reuse_dataset:
        dataset = load_dataset(dataset_path)
        print(f"Loaded {len(dataset)} saved evaluation questions.")
    else:
        question_generator = EvaluationQuestionGenerator(
            model_name=LLM_MODEL_NAME
        )
        dataset = generate_evaluation_dataset(
            indexer=indexer,
            question_generator=question_generator,
            n_seeds=args.seeds,
            candidate_k=args.candidate_k,
            random_seed=args.random_seed,
            output_path=dataset_path,
        )

    if args.dataset_only:
        print("Dataset generation completed. Retrieval evaluation skipped.")
        return

    if not dataset:
        raise RuntimeError("The evaluation dataset is empty.")

    encoder = Encoder(
        model_name=EMBEDDING_MODEL_NAME,
        batch_size=BATCH_SIZE,
    )
    evaluator = RetrievalEvaluator(
        encoder=encoder,
        indexer=indexer,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )

    retrieval_results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for position, item in enumerate(dataset, start=1):
        query_id = item["query_id"]
        question = item["question"]
        print(
            f"[{position}/{len(dataset)}] Retrieving for {query_id}: {question}",
            flush=True,
        )
        retrieval_results[query_id] = evaluator.retrieve_all(question)

    results_path = EVALUATION_DIR / "retrieval_results.json"
    results_path.write_text(
        json.dumps(retrieval_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = evaluate_and_save(
        dataset=dataset,
        retrieval_results=retrieval_results,
        top_k=args.top_k,
        output_dir=EVALUATION_DIR,
    )

    print("\n========== RETRIEVAL EVALUATION ==========")
    for method, method_metrics in summary.items():
        print(f"\n{method.upper()}")
        for metric, value in method_metrics.items():
            print(f"  {metric}: {value:.4f}")

    print(f"\nAll evaluation artifacts saved in: {EVALUATION_DIR}")


if __name__ == "__main__":
    main()
