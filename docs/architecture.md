# System Architecture & Technical Design

## 1. Main Idea & Problem Statement
University students frequently need quick, accurate answers to administrative and academic questions (deadlines, scholarship GPA rules, exam appeals, dormitory policies, course prerequisites). Searching across multiple PDFs and handbooks manually is slow and error-prone. This **University Knowledge Base RAG Assistant** combines semantic vector search (Qdrant) with a Large Language Model (EPAM DIAL or OpenAI-compatible API) to deliver grounded, citation-backed answers through a web chat interface.

## 2. Core Concepts & Design Details
- **Offline Ingestion Pipeline (`src/ingestion.py`, `scripts/ingest_documents.py`)**:
  - Reads `.md`, `.txt`, and `.pdf` documents from `data/documents/`.
  - Extracts structured metadata (`title`, `category`, `section`, `source`, `chunk_index`).
  - Splits Markdown documents by section headings (`#`, `##`, `###`) before applying overlapping boundary-aware chunking (`CHUNK_SIZE=750`, `CHUNK_OVERLAP=120`).
  - Generates deterministic UUIDv5 point IDs so re-running ingestion updates records cleanly without creating duplicates.
- **Embeddings Client (`src/embeddings.py`)**:
  - Uses local `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized vectors, cosine similarity).
  - Dynamically detects vector dimensionality so switching embedding models requires only changing `.env`.
- **Vector Database (`src/vector_database.py`, `docker-compose.yml`)**:
  - Runs **Qdrant** locally via Docker Compose on port `6333` (HTTP) and `6334` (gRPC) with persistent volume storage.
  - Supports metadata filtering by document `category` and minimum similarity `score_threshold` to filter out irrelevant noise.
- **LLM Client (`src/llm_client.py`)**:
  - Supports both **EPAM DIAL** (`AzureOpenAI` client) and any **OpenAI-compatible endpoint** (OpenAI, Gemini, Groq, OpenRouter, Ollama).
  - Enforces a strict grounding system prompt that instructs the model to cite document titles/sections and refuse to hallucinate when context is insufficient.
- **RAG Orchestration (`src/rag_pipeline.py`) & UI (`src/app.py`)**:
  - Embeds user query -> retrieves top-K passages above `score_threshold` -> injects formatted context into LLM prompt -> displays answer + expandable source citations with similarity scores in Streamlit chat UI.

## 3. Dataset Concept
The dataset in `data/documents/` consists of 6 representative, well-annotated university policy documents covering:
1. Academic Calendar & Enrollment (`01_academic_calendar_and_enrollment.md`)
2. Exam Regulations, Grading Scale & Appeals (`02_exam_grading_and_appeals.md`)
3. Scholarships & Tuition (`03_scholarships_and_tuition.md`)
4. Campus Dormitory Handbook (`04_campus_dormitory_handbook.md`)
5. Engineering & Computing Course Catalog (`05_course_catalog_engineering.md`)
6. Library, IT & International Student Services (`06_library_it_and_international_services.md`)

## 4. Technical Requirements
- Python 3.10+
- Docker Desktop (for local Qdrant container)
- Internet access on first run to download `all-MiniLM-L6-v2` (~90 MB) and call the LLM API.

## 5. Current Limitations & Future Improvements
- **Dense-only retrieval**: Uses dense cosine similarity without BM25 hybrid search or cross-encoder reranking.
- **Character-based chunk sizing**: Chunk lengths are measured in characters rather than exact LLM tokens.
- **Single-turn retrieval**: Chat history is displayed in the UI, but retrieval currently embeds only the latest user question without query rewriting for follow-up pronouns.
- **Synthetic dataset**: The included documents are realistic university policy simulations created for demonstration purposes.
