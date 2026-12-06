from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types


class QuestionGenerationError(RuntimeError):
    """Raised when Gemini cannot create a valid evaluation example."""


class EvaluationQuestionGenerator:
    """
    Generate one answerable question and identify its supporting chunk IDs.

    Gemini only sees the candidate pool. Its selected IDs become the relevance
    judgments used later by ranx; retrieval outputs are never shown to Gemini.
    """

    def __init__(self, model_name: str, api_key: str | None = None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise QuestionGenerationError(
                "GEMINI_API_KEY is missing. Add it to the project .env file."
            )
        self.client = genai.Client(api_key=self.api_key)

    def generate(
        self,
        seed_chunk_id: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not candidates:
            raise ValueError("Cannot generate a question from an empty candidate list.")

        candidate_ids = {item["chunk_id"] for item in candidates}
        passages = []
        for item in candidates:
            metadata = item.get("metadata") or {}
            source = metadata.get("source_file", "Unknown source")
            page = metadata.get("page_number", "unknown")
            passages.append(
                f'CHUNK_ID: {item["chunk_id"]}\n'
                f'SOURCE: {source}, page {page}\n'
                f'TEXT:\n{item.get("text", "")}'
            )

        prompt = f"""
You are creating a retrieval evaluation example for a document question-answering system.

The seed chunk is: {seed_chunk_id}

You are given candidate passages retrieved because they are semantically similar
to the seed. Similarity alone does NOT make a passage relevant.

Tasks:
1. Write exactly one clear, natural question that can be answered using the
   supplied passages.
2. Identify ONLY the chunk IDs that contain evidence needed to answer that
   question. Do not mark a chunk relevant merely because it is topically similar.
3. Prefer a question that requires combining information from multiple passages
   when the passages genuinely provide complementary evidence. Do not force this.
4. Select at least one supporting chunk.
5. Use only the supplied passage contents. Do not use outside knowledge.
6. Return only the requested JSON structure.

Candidate passages:
{chr(10).join(passages)}
"""

        schema = {
            "type": "OBJECT",
            "properties": {
                "question": {"type": "STRING"},
                "relevant_chunk_ids": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
                "reasoning": {"type": "STRING"},
            },
            "required": ["question", "relevant_chunk_ids", "reasoning"],
        }

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            payload = json.loads(response.text or "")
        except Exception as exc:
            raise QuestionGenerationError(
                f"Gemini failed to generate a valid evaluation example: {exc}"
            ) from exc

        question = str(payload.get("question", "")).strip()
        relevant_ids = payload.get("relevant_chunk_ids", [])
        reasoning = str(payload.get("reasoning", "")).strip()

        if not question:
            raise QuestionGenerationError("Gemini returned an empty question.")
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise QuestionGenerationError(
                "Gemini must return at least one relevant chunk ID."
            )

        # Reject hallucinated IDs rather than silently accepting bad labels.
        unknown_ids = set(relevant_ids) - candidate_ids
        if unknown_ids:
            raise QuestionGenerationError(
                f"Gemini returned IDs outside the candidate pool: {sorted(unknown_ids)}"
            )

        # Remove duplicate IDs while preserving order.
        relevant_ids = list(dict.fromkeys(relevant_ids))

        return {
            "question": question,
            "relevant_chunk_ids": relevant_ids,
            "reasoning": reasoning,
        }
