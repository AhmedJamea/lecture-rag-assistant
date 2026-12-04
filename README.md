# Research Paper RAG

## Setup

Create the Conda environment and install the project requirements:

```powershell
conda env create -f environment.yml
conda activate rag-system
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` to a Google AI Studio API key.

## Build the index and run the app

```powershell
python -m src.scripts.run_ingestion
streamlit run app.py
```

The embedding vectors and Chroma database are saved in `vector_store/chroma_db`; the BM25 index is saved in `vector_store/bm25_index.pkl`.
