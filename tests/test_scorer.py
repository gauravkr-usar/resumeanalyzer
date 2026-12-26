"""Unit tests for skill extraction, JD parsing, and ATS scoring."""

from app.parser import parse_resume
from app.scorer import calculate_ats_score, compute_tfidf_cosine_similarity
from app.skills import extract_jd_requirements, extract_skills


def test_skill_alias_normalization():
    text = "Built k8s deployments for tf and huggingface rag pipelines with postgres and fastapi."
    skills = extract_skills(text)
    assert "Kubernetes" in skills
    assert "TensorFlow" in skills
    assert "Hugging Face" in skills
    assert "RAG" in skills
    assert "PostgreSQL" in skills
    assert "FastAPI" in skills


def test_jd_requirement_splitting():
    jd = """Senior AI Engineer
    Required Qualifications:
    - 3+ years of experience with Python, FastAPI, RAG, and Docker.
    - Bachelor's degree in Computer Science.

    Preferred / Nice to have:
    - Kubernetes, vLLM, and LangGraph.
    """
    req = extract_jd_requirements(jd)
    assert req.role_title == "Senior AI Engineer"
    assert req.min_years_experience == 3.0
    assert "Python" in req.required_skills
    assert "FastAPI" in req.required_skills
    assert "RAG" in req.required_skills
    assert "Kubernetes" in req.preferred_skills
    assert "vLLM" in req.preferred_skills
    assert "Bachelor's" in req.education_requirements


def test_tfidf_similarity_higher_for_matching_text():
    jd = "Looking for a Python FastAPI AI Engineer with RAG, Qdrant, and Docker experience."
    good_resume = "Python FastAPI AI Engineer experienced in RAG pipelines, Qdrant vector search, and Docker."
    unrelated_resume = "Experienced pastry chef specializing in sourdough bread, croissants, and catering management."

    sim_good = compute_tfidf_cosine_similarity(good_resume, jd)
    sim_bad = compute_tfidf_cosine_similarity(unrelated_resume, jd)
    assert sim_good > sim_bad


def test_calculate_ats_score_ranks_strong_match_above_weak_match():
    jd = """AI Engineer
    Required:
    - 3+ years experience in Python, FastAPI, RAG, Vector Databases, Docker, PostgreSQL.
    Preferred:
    - Gemini API, OpenTelemetry
    """
    jd_req = extract_jd_requirements(jd)

    strong_txt = """Alex | alex@example.com | https://github.com/alex
    SUMMARY
    AI Engineer with 4 years of experience.
    SKILLS
    Python, FastAPI, RAG, Vector Databases, Docker, PostgreSQL, Gemini API, OpenTelemetry
    EXPERIENCE
    AI Engineer | 2021 - Present
    - Built RAG API in FastAPI reducing latency by 40% and saving $10k/month.
    - Scaled PostgreSQL + Vector Databases to 50k+ queries/day.
    EDUCATION
    B.S. Computer Science
    """
    weak_txt = """Sam | sam@example.com
    SUMMARY
    Retail Store Manager with 2 years of experience in inventory and scheduling.
    EXPERIENCE
    Store Manager | 2022 - 2024
    """

    strong_parsed = parse_resume("strong.txt", strong_txt.encode())
    weak_parsed = parse_resume("weak.txt", weak_txt.encode())

    strong_score, strong_verdict, _, strong_skills = calculate_ats_score(strong_parsed, jd, jd_req)
    weak_score, _, _, _ = calculate_ats_score(weak_parsed, jd, jd_req)

    assert strong_score > 75.0
    assert strong_verdict in {"Strong Match", "Good Match"}
    assert len(strong_skills.missing_required_skills) == 0
    assert strong_score > weak_score + 35.0
