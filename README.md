# Research Paper RAG

This app answers questions using the research papers in `data/raw_pdfs`. It retrieves relevant passages with vector and BM25 search, then asks Gemini to write an answer grounded in those passages.

## Run manually on Windows with pip

### 1. Open PowerShell

Open PowerShell and change to the project directory. For this checkout:

```powershell
Set-Location "C:\Users\ahmed\Downloads\DEPI RAG\ml-project"
```

### 2. Install dependencies with pip

Use Python 3.12 or newer, then run this from the project directory. It installs the runtime dependencies from `requirements.txt` without requiring Conda:

```powershell
python -m pip install -r requirements.txt
```

### 3. Configure the Gemini API key

If `.env` does not exist, create it from the example. The conditional avoids overwriting an existing key:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `GEMINI_API_KEY` in `.env` to your Google AI Studio API key, then save the file. Do not commit `.env` or share its key.

### 4. Index the PDFs

Put PDF files in `data/raw_pdfs`, then run:

```powershell
python -m src.scripts.run_ingestion
```

This extracts and chunks the papers, creates embeddings, and writes the vector database to `vector_store/chroma_db` and the BM25 index to `vector_store/bm25_index.pkl`. The first run downloads the embedding model, so it needs an internet connection. Re-run ingestion after adding or changing PDFs.

For Streamlit Community Cloud, commit the generated `vector_store` directory and push it to the repository so the deployed app can load the indexes.

### 5. Start the app

```powershell
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Stop the app with `Ctrl+C` in the terminal.

## Troubleshooting

- **BM25 index not found:** run the ingestion command in step 4.
- **Gemini key missing:** confirm `GEMINI_API_KEY` is set in `.env`, then restart Streamlit.
- **Embedding model download fails:** check your internet connection and rerun ingestion.
