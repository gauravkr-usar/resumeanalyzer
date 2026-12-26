"""Unit tests for resume parsing and structured extraction."""

import io
from docx import Document
import pytest

from app.parser import parse_resume


SAMPLE_TXT = """Jane Doe
jane.doe@example.com | +1 415-555-0100 | https://github.com/janedoe | https://linkedin.com/in/janedoe

SUMMARY
AI Engineer with 5 years of experience in Python, FastAPI, RAG, and PyTorch.

SKILLS
Python, FastAPI, PyTorch, LangChain, Qdrant, Docker, PostgreSQL

EXPERIENCE
Senior AI Engineer | Acme AI | Jan 2022 - Present
- Reduced LLM inference latency by 45% (to 120ms) using vLLM and Asyncio.
- Served 100k+ daily requests with 99.9% uptime.

EDUCATION
M.S. in Computer Science
"""


def test_parse_txt_resume():
    parsed = parse_resume("jane_doe.txt", SAMPLE_TXT.encode("utf-8"))
    assert parsed.file_type == "txt"
    assert parsed.contact.email == "jane.doe@example.com"
    assert parsed.contact.github == "https://github.com/janedoe"
    assert parsed.contact.linkedin == "https://linkedin.com/in/janedoe"
    assert "Python" in parsed.skills_found
    assert "FastAPI" in parsed.skills_found
    assert "RAG" in parsed.skills_found
    assert "experience" in parsed.sections
    assert "education" in parsed.sections
    assert parsed.estimated_years_experience == 5.0
    assert "Master's" in parsed.education_levels
    assert parsed.quantified_achievements_count >= 3


def test_parse_docx_resume():
    doc = Document()
    doc.add_paragraph("John Smith | john@example.com")
    doc.add_paragraph("SKILLS")
    doc.add_paragraph("Python, FastAPI, Docker, RAG, Gemini API")
    doc.add_paragraph("EXPERIENCE")
    doc.add_paragraph("AI Engineer | 2021 - 2024 | Improved accuracy by 25%")

    buf = io.BytesIO()
    doc.save(buf)
    parsed = parse_resume("john.docx", buf.getvalue())

    assert parsed.file_type == "docx"
    assert parsed.contact.email == "john@example.com"
    assert "FastAPI" in parsed.skills_found
    assert "Gemini API" in parsed.skills_found
    assert parsed.estimated_years_experience is not None
    assert parsed.estimated_years_experience >= 2.5


def test_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_resume("resume.exe", b"binary")
