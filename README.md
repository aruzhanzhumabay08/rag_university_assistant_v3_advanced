# 🎓 University Knowledge Base RAG Assistant (Advanced RAG — Module 4)

A Retrieval-Augmented Generation (RAG) AI assistant that answers student questions about academic policies, courses, exams, scholarships, dormitories, and campus services using **Qdrant**, **Sentence-Transformers**, **BM25 Hybrid Search (RRF)**, **Cross-Encoder Re-ranking**, **EPAM DIAL / OpenAI-compatible LLMs**, and **Streamlit**.

## 🎬 Demo Video & Evaluation Report
- **Video Walkthrough Link**: `[PASTE_YOUR_PUBLIC_VIDEO_LINK_HERE]`
- **Advanced RAG Evaluation & Iteration Report**: See [`REPORT.md`](REPORT.md) for metric definitions, automated benchmark results, and before/after comparisons.
- **Architecture Documentation**: See [`docs/architecture.md`](docs/architecture.md).

## 🏗️ Advanced RAG Architecture (Module 4 Upgrade)
1. **Context-Enriched Chunking (`src/ingestion.py`)**: Removes metadata-only H1 header stubs and injects `Document Title`, `Document ID`, `Category`, and `Section` into every chunk's indexed representation.
2. **Domain Query Normalization (`src/query_processor.py`)**: Deterministically expands common student shorthand (`ISO`, `dorm`, `prereqs`, `add/drop`, `finals week`, `wi-fi`) with zero LLM latency.
3. **Hybrid Retrieval (`src/hybrid_retriever.py`)**: Combines **Qdrant Dense Search** (`all-MiniLM-L6-v2`) with **Sparse BM25 (`BM25Okapi`)** using a code-preserving tokenizer (`OPT-201`, `REG-EXAM-2026-02`) fused via **Reciprocal Rank Fusion (RRF)**.
4. **Cross-Encoder Re-ranking & OOD Filtering (`src/reranker.py`)**: Re-scores the top-10 fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` and filters out-of-domain queries (`RERANK_SCORE_THRESHOLD=-2.0`) to prevent hallucinations.
5. **Automated Evaluation Suite (`scripts/evaluate_rag.py` + `data/eval_dataset.json`)**: Benchmarks Baseline (v3), Iteration 1, and Iteration 2 across 30 queries and 5 operational conditions, automatically updating `REPORT.md`.

## 🚀 Quick Start (macOS / Linux)

### 1. Prerequisites
- Python 3.10+
- Docker Desktop (running)
- Local Ollama (`ollama run qwen2.5:1.5b`) OR EPAM DIAL / OpenAI-compatible API key

### 2. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` if needed (default is local Ollama `qwen2.5:1.5b` + `RAG_MODE=hybrid_rerank`).

### 4. Start Qdrant Vector Database
```bash
docker compose up -d
```
Verify Qdrant dashboard at: `http://localhost:6333/dashboard`

### 5. Ingest University Documents (Context-Enriched)
```bash
python -m scripts.ingest_documents --reset
```

### 6. Run Automated Evaluation & Populate `REPORT.md`
```bash
python -m scripts.evaluate_rag
```
*(Optional: add `--use-qdrant-server` to benchmark directly against your Docker Qdrant instance.)*

### 7. Verify All Components
```bash
python -m scripts.verify_system
```

### 8. Launch the Streamlit Web App
```bash
streamlit run src/app.py
```
In the sidebar, you can switch live between **Baseline (v3)**, **Iteration 1**, and **Advanced (Hybrid + Re-rank)** to compare retrieval quality and scores side by side.
