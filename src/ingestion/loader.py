import json
import re
from pathlib import Path
from typing import Any, Dict, List
import fitz


def clean_text(text: str) -> str:
    text = re.sub(r'\n\s*\n', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            last_period = text.rfind('.', start, end)
            last_space = text.rfind(' ', start, end)
            if last_period != -1 and last_period > start + chunk_size // 2:
                end = last_period + 1
            elif last_space != -1:
                end = last_space
                
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        start = end - overlap
        if start >= len(text) or end == len(text):
            break
            
    return chunks

def load_and_chunk_pdfs(papers_dir: Path, chunk_size: int = 800, overlap: int = 150) -> List[Dict[str, Any]]:
    all_chunks = []
    pdf_files = list(papers_dir.glob("*.pdf"))
    
    if not pdf_files:
        raise FileNotFoundError(f"there is no pdfs: {papers_dir}")
        
    print(f"Found {len(pdf_files)} PDF files. Processing...")
    
    for pdf_path in pdf_files:
        doc = fitz.open(pdf_path)
        file_name = pdf_path.name
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            raw_text = page.get_text("text")
            cleaned_text = clean_text(raw_text)
            
            if not cleaned_text:
                continue
                
            page_chunks = chunk_text(cleaned_text, chunk_size=chunk_size, overlap=overlap)
            
            for idx, chunk_content in enumerate(page_chunks):
                chunk_id = f"{pdf_path.stem}_p{page_num + 1}_c{idx}"
                all_chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_content,
                    "metadata": {
                        "source_file": file_name,
                        "page_number": page_num + 1,
                        "section_title": "N/A",
                        "chunk_strategy": f"fixed_{chunk_size}_overlap_{overlap}",
                    }
                })
                
        doc.close()
        
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks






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

    