"""FastAPI application for the AI Resume Analyzer & ATS Matcher."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.ai_analyzer import generate_ai_feedback
from app.embeddings import run_vector_retrieval
from app.models import AnalysisResponse, ParsedResume
from app.parser import SUPPORTED_EXTENSIONS, parse_resume
from app.scorer import calculate_ats_score
from app.skills import extract_jd_requirements
from app.tokenizer import TOKENIZER_NAME, TokenizationStats, chunk_text_by_tokens, count_tokens

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(
    title="AI Resume Analyzer & ATS Matcher",
    description="BPE tokenization, dense vector embeddings, RAG chunk retrieval, and LLM-as-a-Judge ATS scoring.",
    version="2.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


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
    llm_enabled = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "status": "ok",
        "tokenizer": TOKENIZER_NAME,
        "embedding_model": "gemini-embedding-001" if llm_enabled else "local-dense-hash-256d",
        "llm_enabled": llm_enabled,
        "llm_model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash") if llm_enabled else None,
    }


@app.post("/api/parse", response_model=ParsedResume)
async def parse_resume_endpoint(file: UploadFile = File(...)):
    """Upload and parse a resume into structured sections, skills, contact info, and token count."""
    content = await file.read()
    filename = _validate_upload(file, content)
    try:
        parsed = parse_resume(filename, content)
        parsed.token_count = count_tokens(parsed.raw_text)
        return parsed
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_resume_endpoint(
    file: UploadFile = File(...),
    job_description: str = Form(..., min_length=20),
):
    """Run full AI pipeline: parse -> BPE tokenize & chunk -> vector embed & retrieve -> ATS score -> AI feedback."""
    content = await file.read()
    filename = _validate_upload(file, content)

    try:
        parsed_resume = parse_resume(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # 1. BPE Tokenization & Chunking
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

    # 2. Dense Vector Embedding & Chunk Retrieval
    vector_result = run_vector_retrieval(parsed_resume.raw_text, job_description, chunks)

    # 3. Skill Extraction & Hybrid ATS Scoring
    jd_req = extract_jd_requirements(job_description)
    overall_score, verdict, breakdown, skill_analysis = calculate_ats_score(
        parsed_resume, job_description, jd_req, vector_result
    )

    # 4. LLM Judge / NLP Feedback
    feedback = await generate_ai_feedback(
        overall_score,
        breakdown,
        skill_analysis,
        parsed_resume,
        job_description,
        jd_req,
        vector_result,
    )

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
