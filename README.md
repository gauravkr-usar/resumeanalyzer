# AI Resume Analyzer & ATS Matcher

A Python + FastAPI application that parses uploaded resumes (`PDF`, `DOCX`, `TXT`, `MD`), tokenizes and chunks text with BPE (`tiktoken`), embeds chunks into dense vectors for RAG-style retrieval against a Job Description (JD), computes a weighted ATS score (`0–100`), and generates structured AI engineering feedback.

## Architecture & AI Pipeline

1. **Multi-Format Document Parser (`app/parser.py`)**
   - Extracts text from `.pdf` (`pypdf`), `.docx` (`python-docx`, including tables), and `.txt`/`.md`.
   - Extracts contact details (email, phone, GitHub, LinkedIn), standard sections, education levels, quantified impact metrics, and merged date-range years of experience.
2. **BPE Tokenization & Overlapping Chunking (`app/tokenizer.py`)**
   - Counts exact BPE tokens using `tiktoken` (`cl100k_base`) and splits resumes into overlapping token-bounded chunks (`chunk_size=200`, `overlap=40`).
3. **Dense Vector Embeddings & RAG Retrieval (`app/embeddings.py`)**
   - **Cloud Neural Embeddings**: Uses `gemini-embedding-001` (768-dim) via `google-genai` when `GEMINI_API_KEY` is configured.
   - **Local Dense Embeddings**: Uses a 256-dim L2-normalized `numpy` feature-hashing embedder (`local-dense-hash-256d`) over word unigrams, bigrams, and character 4-grams when running offline or without an API key.
   - Performs vectorized cosine similarity retrieval to match each JD requirement to its top-scoring resume chunk.
4. **Skill Taxonomy & Hybrid ATS Scoring (`app/skills.py`, `app/scorer.py`)**
   - Normalizes AI/ML, LLM, RAG, vector DB, backend, and MLOps skill aliases (`k8s` → `Kubernetes`, `tf` → `TensorFlow`, `hf` → `Hugging Face`, `genai` → `Generative AI`) and separates JD skills into **Required** vs. **Preferred**.
   - Weighted `0–100` ATS score:
     - **Skills Match (40%)**
     - **Semantic Relevance (25%)** — 60% dense vector similarity + 40% TF-IDF bigram similarity
     - **Experience Alignment (20%)**
     - **ATS Readability (15%)**
5. **Structured LLM-as-a-Judge (`app/ai_analyzer.py`)**
   - Uses `google-genai` (`gemini-3.5-flash-lite` with Pydantic `response_schema`) fed with retrieved RAG chunk evidence when `GEMINI_API_KEY` is set, with a deterministic NLP fallback otherwise.

## Tech Stack

- **Backend**: Python 3.14, FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `python-dotenv`
- **AI / NLP / Vectors**: `tiktoken`, `numpy`, `google-genai` (`gemini-embedding-001`, `gemini-2.5-flash`), custom TF-IDF + skill taxonomy
- **Parsing**: `pypdf`, `python-docx`
- **Frontend**: Semantic HTML5, modern CSS (`light-dark()`, `<progress>`), vanilla JS
- **Tests**: `pytest`, FastAPI `TestClient`

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure Gemini API key for gemini-embedding-001 + gemini-2.5-flash
copy .env.example .env

# 4. Run the FastAPI server
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the web UI, or `http://127.0.0.1:8000/docs` for Swagger API docs.

## API Endpoints

- `GET /` — Interactive Web UI
- `GET /api/health` — Health check & active tokenizer/embedding/LLM configuration
- `POST /api/parse` — Upload a resume (`file`) and get structured parsed fields + token count
- `POST /api/analyze` — Upload a resume (`file`) + `job_description` form field for full ATS scoring & RAG/LLM analysis

## Running Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```
