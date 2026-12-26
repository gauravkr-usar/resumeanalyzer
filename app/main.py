"""FastAPI application for the AI Resume Analyzer & ATS Matcher."""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.ai_analyzer import generate_ai_feedback
from app.embeddings import run_vector_retrieval
from app.models import AnalysisResponse, ParsedResume
from app.parser import SUPPORTED_EXTENSIONS, parse_resume_with_llm
from app.scorer import calculate_ats_score
from app.skills import extract_jd_requirements_with_llm
from app.tokenizer import TOKENIZER_NAME, TokenizationStats, chunk_text_by_tokens, count_tokens

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(
    title="AI Resume Analyzer & ATS Matcher",
    description="LLM resume & JD parsing, BPE tokenization, Gemini vector embeddings, RAG retrieval, and LLM-as-a-Judge ATS scoring.",
    version="2.1.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _require_gemini_api_key() -> str:
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured. Add GEMINI_API_KEY to your .env file (get a free key at https://aistudio.google.com/apikey).",
        )
    return api_key


def _validate_upload(file: UploadFile, content: bytes) -> str:
    filename = file.filename or "resume.txt"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB size limit.")
    return filename


@app.get("/", include_in_schema=False)
async def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"message": "AI Resume Analyzer API is running. Visit /docs for Swagger UI."}
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check():
    load_dotenv(override=True)
    llm_enabled = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "status": "ok",
        "tokenizer": TOKENIZER_NAME,
        "embedding_model": "gemini-embedding-001",
        "llm_enabled": llm_enabled,
        "llm_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    }


@app.post("/api/parse", response_model=ParsedResume)
async def parse_resume_endpoint(file: UploadFile = File(...)):
    """Upload and parse a resume into structured fields using Gemini LLM."""
    api_key = _require_gemini_api_key()
    content = await file.read()
    filename = _validate_upload(file, content)
    try:
        parsed = await parse_resume_with_llm(filename, content, api_key=api_key)
        parsed.token_count = count_tokens(parsed.raw_text)
        return parsed
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM parsing failed: {exc}") from exc


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_resume_endpoint(
    file: UploadFile = File(...),
    job_description: str = Form(..., min_length=20),
):
    """Run full LLM + Vector pipeline: LLM parse -> BPE tokenize & chunk -> Gemini embed & retrieve -> ATS score -> LLM Judge."""
    api_key = _require_gemini_api_key()
    content = await file.read()
    filename = _validate_upload(file, content)

    try:
        # 1. Parallel LLM parsing of Resume & Job Description
        parsed_resume, jd_req = await asyncio.gather(
            parse_resume_with_llm(filename, content, api_key=api_key),
            extract_jd_requirements_with_llm(job_description, api_key=api_key),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM parsing failed: {exc}") from exc

    # 2. BPE Tokenization & Chunking
    resume_tokens = count_tokens(parsed_resume.raw_text)
    parsed_resume.token_count = resume_tokens
    jd_tokens = count_tokens(job_description)
    chunks = chunk_text_by_tokens(parsed_resume.raw_text, chunk_size=200, overlap=40)
    tokenization_stats = TokenizationStats(
        tokenizer=TOKENIZER_NAME,
        resume_tokens=resume_tokens,
        jd_tokens=jd_tokens,
        chunk_count=len(chunks),
        chunk_size_limit=200,
        chunk_overlap=40,
    )

    try:
        # 3. Gemini Dense Vector Embedding & Chunk Retrieval
        vector_result = run_vector_retrieval(
            parsed_resume.raw_text, job_description, chunks, require_api_key=True
        )

        # 4. Hybrid ATS Scoring
        overall_score, verdict, breakdown, skill_analysis = calculate_ats_score(
            parsed_resume, job_description, jd_req, vector_result
        )

        # 5. Structured LLM Judge Feedback
        feedback = await generate_ai_feedback(
            overall_score,
            breakdown,
            skill_analysis,
            parsed_resume,
            job_description,
            jd_req,
            vector_result,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini AI evaluation failed: {exc}") from exc

    return AnalysisResponse(
        overall_ats_score=overall_score,
        verdict=verdict,
        breakdown=breakdown,
        skill_analysis=skill_analysis,
        parsed_resume=parsed_resume,
        jd_requirements=jd_req,
        tokenization=tokenization_stats,
        vector_retrieval=vector_result,
        feedback=feedback,
    )
