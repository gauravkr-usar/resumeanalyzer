"""Integration tests for FastAPI endpoints."""

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "llm_enabled" in data


def test_serve_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI Resume Analyzer" in resp.text


def test_parse_and_analyze_endpoints():
    resume_bytes = b"""Taylor Kim
    taylor@example.com | https://github.com/taylorkim
    SKILLS
    Python, FastAPI, Pydantic, RAG, OpenAI API, Docker, PostgreSQL
    EXPERIENCE
    AI Engineer | 2022 - Present
    - Built RAG service in FastAPI with 35% faster response times.
    EDUCATION
    B.S. Computer Science
    """
    jd_text = (
        "AI Engineer\n"
        "Required: 2+ years of Python, FastAPI, RAG, Docker, PostgreSQL, OpenAI API.\n"
        "Preferred: Kubernetes, Gemini API."
    )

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
    assert 0 <= body["overall_ats_score"] <= 100
    assert body["verdict"] in {"Strong Match", "Good Match", "Moderate Match", "Needs Tailoring"}
    assert "FastAPI" in body["skill_analysis"]["matched_required_skills"]
    assert body["feedback"]["mode"] in {"deterministic-nlp", "gemini-llm"}


def test_reject_invalid_file_type():
    resp = client.post(
        "/api/analyze",
        files={"file": ("malware.exe", b"nope", "application/octet-stream")},
        data={"job_description": "Python FastAPI AI Engineer with 3+ years of experience."},
    )
    assert resp.status_code == 400
