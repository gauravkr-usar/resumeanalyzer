"""Resume document parser (PDF, DOCX, TXT/MD) and structured entity extractor."""

import io
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from docx import Document
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

from app.models import ContactInfo, ParsedResume
from app.skills import extract_skills

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

SECTION_HEADERS: Dict[str, List[str]] = {
    "summary": ["summary", "professional summary", "profile", "about", "objective", "overview"],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "career history",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "tools",
    ],
    "projects": ["projects", "key projects", "selected projects", "personal projects"],
    "education": ["education", "academic background", "qualifications"],
    "certifications": ["certifications", "certificates", "licenses", "awards"],
}


def extract_text_from_bytes(filename: str, content: bytes) -> Tuple[str, str]:
    """Extract raw text from PDF, DOCX, or plain-text bytes."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages), "pdf"

    if lower.endswith(".docx"):
        doc = Document(io.BytesIO(content))
        parts: List[str] = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts), "docx"

    if lower.endswith(".txt") or lower.endswith(".md"):
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1", errors="replace")
        return text, lower.rsplit(".", 1)[-1]

    raise ValueError(f"Unsupported file format for '{filename}'. Supported: PDF, DOCX, TXT, MD.")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_contact(text: str) -> ContactInfo:
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}", text
    )
    linkedin_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?", text, re.I)
    github_match = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?", text, re.I)
    all_links = re.findall(r"https?://[^\s)>\]\"']+", text, re.I)

    return ContactInfo(
        email=email_match.group(0) if email_match else None,
        phone=phone_match.group(0).strip() if phone_match else None,
        linkedin=linkedin_match.group(0) if linkedin_match else None,
        github=github_match.group(0) if github_match else None,
        links=list(dict.fromkeys(all_links))[:10],
    )


def _segment_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, List[str]] = {}
    current_section = "header"
    sections[current_section] = []

    header_lookup: Dict[str, str] = {}
    for canonical, aliases in SECTION_HEADERS.items():
        for alias in aliases:
            header_lookup[alias] = canonical

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = re.sub(r"[:\-_#|*]+", "", line).strip().lower()
        if len(normalized) <= 40 and normalized in header_lookup:
            current_section = header_lookup[normalized]
            sections.setdefault(current_section, [])
            continue
        sections.setdefault(current_section, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def _estimate_years_experience(text: str, experience_text: str) -> Optional[float]:
    # 1. Look for explicit statements like "5+ years of experience"
    explicit = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        vals = [float(v) for v in explicit if 0 < float(v) <= 40]
        if vals:
            return round(max(vals), 1)

    # 2. Parse date ranges in experience section (or full text if section missing)
    target = experience_text or text
    current_year = datetime.now().year
    current_month = datetime.now().month

    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }

    range_re = re.compile(
        r"(?:(?P<m1>[A-Za-z]{3,9})\s+)?(?P<y1>(?:19|20)\d{2})\s*[-–—to]+\s*"
        r"(?:(?P<present>present|current|now)|(?:(?P<m2>[A-Za-z]{3,9})\s+)?(?P<y2>(?:19|20)\d{2}))",
        re.IGNORECASE,
    )

    intervals: List[Tuple[int, int]] = []
    for m in range_re.finditer(target):
        y1 = int(m.group("y1"))
        m1 = month_map.get((m.group("m1") or "")[:3].lower(), 1)
        if m.group("present"):
            y2, m2 = current_year, current_month
        else:
            y2 = int(m.group("y2"))
            m2 = month_map.get((m.group("m2") or "")[:3].lower(), 12)
        start = y1 * 12 + m1
        end = max(start, y2 * 12 + m2)
        if 1980 <= y1 <= current_year and (end - start) <= 40 * 12:
            intervals.append((start, end))

    if not intervals:
        return None

    # Merge overlapping intervals so concurrent roles aren't double-counted
    intervals.sort()
    merged: List[Tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))

    total_months = sum(max(1, e - s) for s, e in merged)
    return round(total_months / 12.0, 1)


def _extract_education(text: str) -> List[str]:
    found: List[str] = []
    patterns = [
        ("PhD", r"\b(ph\.?d|doctorate)\b"),
        ("Master's", r"\b(master'?s|m\.?s\.?|m\.?tech|m\.?eng|mba)\b"),
        ("Bachelor's", r"\b(bachelor'?s|b\.?s\.?|b\.?tech|b\.?e\.?|b\.?sc)\b"),
    ]
    for label, pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            found.append(label)
    return found


def _count_quantified_achievements(text: str) -> int:
    # Matches metrics like "35%", "$1.2M", "10x", "200ms", "50k+ users", "99.9%"
    matches = re.findall(
        r"(?:\$?\d+(?:\.\d+)?\s*(?:%|x|ms|s|k\+?|m\+?|b\+?)\b|\b\d+(?:\.\d+)?%\s+\w+)",
        text,
        flags=re.IGNORECASE,
    )
    return len(matches)


def parse_resume(filename: str, content: bytes) -> ParsedResume:
    """Parse an uploaded resume file into structured fields for ATS analysis."""
    raw_extracted, file_type = extract_text_from_bytes(filename, content)
    cleaned = _clean_text(raw_extracted)
    if not cleaned:
        raise ValueError("Could not extract any readable text from the uploaded resume.")

    sections = _segment_sections(cleaned)
    contact = _extract_contact(cleaned)
    skills = extract_skills(cleaned)
    years_exp = _estimate_years_experience(cleaned, sections.get("experience", ""))
    education = _extract_education(sections.get("education", cleaned))
    quant_count = _count_quantified_achievements(cleaned)

    return ParsedResume(
        filename=filename,
        file_type=file_type,
        raw_text=cleaned,
        word_count=len(cleaned.split()),
        contact=contact,
        sections=sections,
        skills_found=skills,
        estimated_years_experience=years_exp,
        education_levels=education,
        quantified_achievements_count=quant_count,
    )


class _LLMSection(BaseModel):
    name: str
    content: str


class _LLMResumeSchema(BaseModel):
    contact: ContactInfo
    sections: List[_LLMSection] = Field(default_factory=list)
    skills_found: List[str] = Field(default_factory=list)
    estimated_years_experience: Optional[float] = None
    education_levels: List[str] = Field(default_factory=list)
    quantified_achievements_count: int = 0


async def parse_resume_with_llm(
    filename: str,
    content: bytes,
    api_key: str,
    model: Optional[str] = None,
) -> ParsedResume:
    """Extract text from resume bytes and parse structured fields using Gemini LLM."""
    raw_extracted, file_type = extract_text_from_bytes(filename, content)
    cleaned = _clean_text(raw_extracted)
    if not cleaned:
        raise ValueError("Could not extract any readable text from the uploaded resume.")

    llm_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    client = genai.Client(api_key=api_key)

    prompt = (
        "You are an expert ATS Resume Parser.\n"
        "Extract structured information from the resume text below.\n"
        "- Normalize section names to lowercase (e.g. summary, experience, skills, projects, education, certifications).\n"
        "- Extract all technical, AI/ML, cloud, and engineering skills into skills_found.\n"
        "- Calculate total non-overlapping years of professional experience in estimated_years_experience.\n"
        "- Count bullet points/statements that include concrete numbers, percentages, latency, or dollar metrics in quantified_achievements_count.\n\n"
        f"Resume Text:\n{cleaned[:12000]}"
    )

    response = await client.aio.models.generate_content(
        model=llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_LLMResumeSchema,
            temperature=0.0,
        ),
    )
    parsed = json.loads(response.text)
    sections_dict = {
        s["name"].strip().lower(): s["content"].strip()
        for s in parsed.get("sections", [])
        if s.get("name") and s.get("content")
    }

    return ParsedResume(
        filename=filename,
        file_type=file_type,
        raw_text=cleaned,
        word_count=len(cleaned.split()),
        contact=ContactInfo(**(parsed.get("contact") or {})),
        sections=sections_dict,
        skills_found=parsed.get("skills_found", []),
        estimated_years_experience=parsed.get("estimated_years_experience"),
        education_levels=parsed.get("education_levels", []),
        quantified_achievements_count=parsed.get("quantified_achievements_count", 0),
    )
