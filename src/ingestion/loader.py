import re
from pathlib import Path
from typing import Any, Dict, List
import fitz
import unicodedata
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR()

def ocr_from_page (doc: fitz.Document, page: fitz.Page, has_text: bool, seen_xref: set):
    ocr_parts = []
    if not has_text:
        pix = page.get_pixmap(dpi=100)
        result , _ = ocr_engine(pix.tobytes("png"))
        if result:
            ocr_parts.append(" ".join(line[1] for line in result if line[1].strip()))
        return "\n".join(ocr_parts)

    for img in page.get_image_info(xrefs=True):
        xref = img.get("xref", 0)
        if not xref or xref in seen_xref:
            continue
        seen_xref.add(xref)
        base_img = doc.extract_image(xref)
        if base_img.get("width", 0) >= 120 and base_img.get("height", 0) >= 60:
            result, _ = ocr_engine(base_img["image"])
            if result:
                ocr_parts.append(" ".join(line[1] for line in result if line[1].strip()))

    return "\n".join(ocr_parts)


    
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\xad", "")
    text = re.sub(r'\n\s*\n', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def remove_repeaded_lines(pages:List):
    if len(pages) <4:
        return pages
    counts ={}
    for page in pages:
        for line in set(page.splitlines()):
            line = line.strip()
            if line:
                counts[line] = counts.get(line,0)+1

    repeated = set()
    for line , count in counts.items():
        if count>=3 and count>=len(pages)*0.4:
            repeated.add(line)

    cleaned_pages = []
    for page in pages:
        lines = [line for line in page.splitlines() if line.strip() not in repeated]
        cleaned_pages.append("\n".join(lines))

    return cleaned_pages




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
            elif last_space != -1 and last_space > start + chunk_size // 2:
                end = last_space
                
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  
    return chunks

def load_and_chunk_pdfs(papers_dir: Path, chunk_size: int = 800, overlap: int = 150) -> List[Dict[str, Any]]:
    all_chunks = []
    pdf_files = list(papers_dir.glob("*.pdf"))
    
    if not pdf_files:
        raise FileNotFoundError(f"there is no pdfs: {papers_dir}")
        
    print(f"Found {len(pdf_files)} PDF files. Processing...")
    
    for i,pdf_path in enumerate(pdf_files, start=1):
        doc = fitz.open(pdf_path)
        file_name = pdf_path.name
        print(f"[{i}/{len(pdf_files)}] Processing {file_name} ({len(doc)} pages)...", flush=True)
        seen_xref = set()
        pages_text = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            raw_text = page.get_text("text")
            ocr_text = ocr_from_page(doc, page, has_text=bool(raw_text.strip()),seen_xref=seen_xref)
            if ocr_text:
                raw_text = f"{raw_text}\n{ocr_text}"
            pages_text.append(clean_text(raw_text))
        doc.close()
        pages_text = remove_repeaded_lines(pages_text)
        for page_num , cleaned_text in enumerate(pages_text):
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
                        "chunk_strategy": f"fixed_{chunk_size}_overlap_{overlap}",
                    }
                })
                
        
        
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks



    