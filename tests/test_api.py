"""Integration tests for FastAPI endpoints (strict LLM + Gemini Embeddings pipeline)."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["embedding_model"] == "gemini-embedding-001"
    assert "llm_enabled" in data


def test_serve_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI Resume Analyzer" in resp.text


def test_missing_api_key_returns_503(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with patch("app.main.load_dotenv"):
        resp = client.post(
            "/api/analyze",
            files={"file": ("taylor.txt", b"Taylor Kim\nPython FastAPI", "text/plain")},
            data={"job_description": "Python FastAPI AI Engineer with 3+ years of experience."},
        )
    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]


def test_parse_and_analyze_with_mocked_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")

    parsed_resume_json = json.dumps(
        {
            "contact": {
                "email": "taylor@example.com",
                "phone": None,
                "linkedin": None,
                "github": "https://github.com/taylorkim",
                "links": [],
            },
            "sections": [
                {"name": "skills", "content": "Python, FastAPI, Pydantic, RAG, Gemini API, Docker, PostgreSQL"},
                {"name": "experience", "content": "AI Engineer | 2022 - Present | 35% faster responses"},
                {"name": "education", "content": "B.S. Computer Science"},
            ],
            "skills_found": ["Python", "FastAPI", "Pydantic", "RAG", "Gemini API", "Docker", "PostgreSQL"],
            "estimated_years_experience": 3.0,
            "education_levels": ["Bachelor's"],
            "quantified_achievements_count": 2,
        }
    )

    jd_req_json = json.dumps(
        {
            "role_title": "AI Engineer",
            "required_skills": ["Python", "FastAPI", "RAG", "Docker", "PostgreSQL"],
            "preferred_skills": ["Kubernetes", "Gemini API"],
            "min_years_experience": 2.0,
            "education_requirements": ["Bachelor's"],
        }
    )

    judge_json = json.dumps(
        {
            "executive_summary": "Strong AI Engineer match with FastAPI and RAG production experience.",
            "strengths": ["Matches all 5 required skills including FastAPI and RAG."],
            "gaps": ["Kubernetes is not listed."],
            "ats_warnings": [],
            "rewrite_suggestions": ["Add Kubernetes orchestration experience if applicable."],
        }
    )

    async def fake_generate_content(model, contents, config):
        if "ATS Resume Parser" in contents:
            return SimpleNamespace(text=parsed_resume_json)
        if "Job Description" in contents and "ATS Judge" not in contents:
            return SimpleNamespace(text=jd_req_json)
        return SimpleNamespace(text=judge_json)

    def fake_embed_content(model, contents, config):
        embs = [SimpleNamespace(values=[0.1] * 768) for _ in contents]
        return SimpleNamespace(embeddings=embs)

    fake_client = MagicMock()
    fake_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    fake_client.models.embed_content = MagicMock(side_effect=fake_embed_content)

    resume_bytes = b"""Taylor Kim
    taylor@example.com | https://github.com/taylorkim
    SKILLS
    Python, FastAPI, Pydantic, RAG, Gemini API, Docker, PostgreSQL
    EXPERIENCE
    AI Engineer | 2022 - Present
    - Built RAG service in FastAPI with 35% faster response times.
    EDUCATION
    B.S. Computer Science
    """
    jd_text = (
        "AI Engineer\n"
        "Required: 2+ years of Python, FastAPI, RAG, Docker, PostgreSQL.\n"
        "Preferred: Kubernetes, Gemini API."
    )

    with (
        patch("app.main.load_dotenv"),
        patch("app.parser.genai.Client", return_value=fake_client),
        patch("app.skills.genai.Client", return_value=fake_client),
        patch("app.embeddings.genai.Client", return_value=fake_client),
        patch("app.ai_analyzer.genai.Client", return_value=fake_client),
    ):
        parse_resp = client.post(
            "/api/parse",
            files={"file": ("taylor.txt", resume_bytes, "text/plain")},
        )
        assert parse_resp.status_code == 200
        assert "FastAPI" in parse_resp.json()["skills_found"]

        analyze_resp = client.post(
            "/api/analyze",
            files={"file": ("taylor.txt", resume_bytes, "text/plain")},
            data={"job_description": jd_text},
        )

    assert analyze_resp.status_code == 200
    body = analyze_resp.json()
    assert body["feedback"]["mode"] == "gemini-llm"
    assert body["vector_retrieval"]["embedding_model"] == "gemini-embedding-001"
    assert body["vector_retrieval"]["vector_dimensions"] == 768
    assert "FastAPI" in body["skill_analysis"]["matched_required_skills"]


def test_reject_invalid_file_type(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    with patch("app.main.load_dotenv"):
        resp = client.post(
            "/api/analyze",
            files={"file": ("malware.exe", b"nope", "application/octet-stream")},
            data={"job_description": "Python FastAPI AI Engineer with 3+ years of experience."},
        )
    assert resp.status_code == 400
