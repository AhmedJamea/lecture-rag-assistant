# Generative Question Answering from Lecture Slides
### A Retrieval-Augmented Generation (RAG) System for the DEPI Machine Learning Track

An intelligent question-answering assistant that helps DEPI Machine Learning students understand and review their lecture materials through context-aware answers grounded in the actual course slides.

Instead of relying on general-purpose LLM knowledge, the system retrieves relevant passages from the course materials and uses them to generate evidence-based answers with source citations.

**[Live Application](https://rag-project-depi.streamlit.app/)**

---

## Overview

Students often use general-purpose AI assistants to understand technical concepts. However, their answers may introduce information outside the course syllabus, use terminology different from the lectures, or provide explanations that do not align with the material being studied.

This project addresses that problem by building a dedicated RAG-based assistant that uses DEPI Machine Learning lecture slides as its knowledge source.

The system combines document processing, OCR, semantic search, keyword retrieval, hybrid ranking, and grounded answer generation to provide relevant and traceable answers.

## Key Features

### 1. Document Processing & OCR
- Extracts text from PDF lecture slides using **PyMuPDF**.
- Uses **RapidOCR** to process scanned pages and image-based content.
- Cleans extracted text by normalizing whitespace and removing unnecessary characters and repeated headers and footers.
- Preserves page-level information for source tracking.

### 2. Intelligent Text Chunking
- Splits extracted lecture content into smaller passages for efficient retrieval.
- Uses configurable chunk size and overlap.
- Preserves source file and page metadata for every chunk.
- Assigns unique IDs to indexed chunks.

**Default configuration:**
| Parameter | Value |
|---|---:|
| Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Indexed Chunks | 1,571 |

### 3. Dual Indexing Strategy

The system maintains two complementary retrieval indexes:

**Semantic Index — ChromaDB**
- Converts chunks into vector embeddings using Sentence Transformers.
- Uses the `all-MiniLM-L6-v2` embedding model.
- Stores normalized embeddings, documents, IDs, and metadata.
- Uses cosine distance for semantic similarity search.
- Retrieves conceptually relevant passages even when the wording differs from the query.

**Keyword Index — BM25**
- Implements keyword-based retrieval using BM25Okapi.
- Tokenizes documents and queries for keyword matching.
- Persists the BM25 index and associated chunks using Pickle.

### 4. Hybrid Retrieval with Reciprocal Rank Fusion (RRF)

Rather than depending on a single retrieval strategy, the system combines semantic and keyword search.

- **Semantic Search:** Finds passages based on conceptual similarity.
- **Keyword Search:** Finds passages based on query-term relevance.
- **Hybrid Search:** Combines both ranked result lists using Reciprocal Rank Fusion (RRF).

RRF produces a unified ranking that benefits from both semantic understanding and exact keyword matching.

### 5. Grounded Answer Generation

- Integrates the Google Gemini API for natural-language answer generation.
- Supplies retrieved passages and their source information as context.
- Instructs the model to answer using the provided evidence.
- Avoids unsupported claims and information outside the retrieved context.
- Includes citations referencing supporting passages.
- Abstains when the retrieved evidence does not support an answer.

### 6. Interactive Chat Interface

Built with Streamlit, the application provides:

- A conversational interface for asking questions about lecture materials.
- A New Chat option.
- A sidebar displaying the knowledge base size.
- Configurable Top-K retrieval settings.
- Generated answers with inline citations.
- An expandable Sources and Citations section for inspecting retrieved passages.

### 7. Retrieval Evaluation Pipeline

A dedicated evaluation pipeline was implemented to measure and compare the performance of different retrieval strategies.

The evaluation compares:
- Semantic Search
- Keyword Search
- Hybrid Search

It uses relevance judgments and the following information retrieval metrics:

| Metric | Description |
|---|---|
| Precision@5 | Proportion of relevant passages among the top five results. |
| Recall@5 | Proportion of relevant passages retrieved in the top five. |
| MAP@5 | Mean Average Precision across queries. |
| MRR@5 | Ranking position of the first relevant passage. |
| Hit Rate@5 | Proportion of queries with at least one relevant result in the top five. |

**Latest Evaluation Results**

| Metric | Semantic | Keyword | Hybrid |
|---|---:|---:|---:|
| Precision@5 | 0.3368 | 0.2842 | **0.3474** |
| Recall@5 | 0.8947 | 0.7763 | **0.9079** |
| MAP@5 | 0.7943 | 0.7294 | **0.8254** |
| MRR@5 | **0.9184** | 0.8947 | 0.9123 |
| Hit Rate@5 | **1.0000** | 0.9474 | **1.0000** |

**Key Findings**
- Hybrid Search achieved the highest Precision@5, Recall@5, and MAP@5.
- Semantic Search achieved the highest MRR@5.
- Both Semantic and Hybrid Search achieved a 100% Hit Rate@5.
- Hybrid Search demonstrated the strongest overall retrieval performance in the evaluated dataset.

These results highlight the benefits of combining semantic and keyword-based retrieval.

---

## System Architecture

The project follows a modular RAG pipeline consisting of the following stages:

1. **Document Loading:** Read lecture PDFs and extract text using PyMuPDF and RapidOCR.
2. **Text Processing:** Clean extracted content and split it into overlapping chunks.
3. **Embedding Generation:** Generate normalized embeddings using Sentence Transformers.
4. **Dual Indexing:** Store vector embeddings in ChromaDB and build a BM25 keyword index.
5. **Retrieval:** Perform semantic and keyword searches independently.
6. **Rank Fusion:** Combine retrieval rankings using Reciprocal Rank Fusion.
7. **Answer Generation:** Pass retrieved evidence to Google Gemini.
8. **Response Delivery:** Display grounded answers with inline citations through Streamlit.
9. **Evaluation:** Measure and compare retrieval performance using information retrieval metrics.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Streamlit | Interactive web application |
| PyMuPDF | PDF text extraction |
| RapidOCR | OCR for scanned and image-based content |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Pretrained embedding model |
| ChromaDB | Vector database |
| BM25Okapi | Keyword-based retrieval |
| Reciprocal Rank Fusion | Hybrid result ranking |
| Google Gemini API | Grounded answer generation |
| Pickle | BM25 index persistence |
| ranx | Retrieval evaluation metrics |
| python-dotenv | Environment variable management |

---

## Application

The application provides a simple interface for interacting with the indexed lecture materials.

**Main Interface**

<img width="1280" height="626" alt="image_2026-12-06_18-07-22" src="https://github.com/user-attachments/assets/6cdfa925-0f8b-496b-9403-aa4f2fd880dc" />

- Displays the current knowledge base size.
- Provides chat functionality and retrieval settings.

**Generated Answers**

<img width="1280" height="619" alt="image_2026-12-06_18-06-44" src="https://github.com/user-attachments/assets/7759750a-544f-4d01-aaac-fc58685c20e8" />

- Generates explanations based on retrieved lecture passages.
- Includes inline citations and an expandable sources section.

**Source Verification**
- Allows users to inspect the retrieved passages and trace generated answers back to the original lecture materials.

**Try the application:** https://rag-project-depi.streamlit.app/

---

## System Architecture

The following diagram illustrates the complete RAG pipeline, from document ingestion to grounded answer generation and retrieval evaluation.

<img width="484" height="448" alt="{3A1BAF11-7737-4BB5-B748-8CC4B6FD3F72}" src="https://github.com/user-attachments/assets/fc45780f-2e1e-4808-9626-b6dcdd866a6c" />


## Run Locally

### Prerequisites
- Python 3.12 or newer
- Git
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd ml-project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

### 5. Add Lecture Materials

Place the DEPI Machine Learning lecture PDF files inside:

```text
data/raw_pdfs/
```

### 6. Run the Ingestion Pipeline

```bash
python -m src.scripts.run_ingestion
```

This pipeline extracts and processes the lecture materials, generates embeddings, and builds both the ChromaDB vector index and BM25 keyword index.

### 7. Launch the Application

```bash
streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

> **Note:** Keep your API key private. Never commit your `.env` file to the repository.

---

## Project Goals

The main goal is to make course materials easier to explore and understand through a dedicated AI assistant that provides relevant, traceable, and course-grounded answers.

By combining hybrid retrieval with evidence-based generation and a dedicated evaluation pipeline, the project goes beyond a basic chatbot to explore practical techniques for building and evaluating Retrieval-Augmented Generation systems.

---

**Project:** DEPI Machine Learning RAG System  
**Application:** Generative Question Answering from Lecture Slides  
**Technology:** Retrieval-Augmented Generation (RAG)
