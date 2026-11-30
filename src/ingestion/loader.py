import json
from pathlib import Path


def load_chunks(json_path: Path):
    path = Path(json_path)
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    normalized_chunks = []
    for i,item in enumerate(raw_data):
        text=(
            item.get("text")
        ).strip()
        if not text:
            continue
        chunk_id = item.get("chunk_id")
        meta = item.get("metadata") or {}
        clean_meta = {
            "source_file":meta.get("source_file"),
            "page_number":meta.get("page_number"),
            "section_title":meta.get("section_title"),
            "chunk_strategy":meta.get("chunk_strategy")
        }
        normalized_chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": clean_meta,
        })
    return normalized_chunks

    