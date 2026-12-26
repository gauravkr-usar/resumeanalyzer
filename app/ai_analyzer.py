"""AI Judge & Feedback generator using official google-genai SDK (structured outputs) + deterministic NLP fallback."""

import json
import os
from typing import List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.embeddings import VectorRetrievalResult
from app.models import (
    AIFeedback,
    JDRequirements,
    ParsedResume,
    ScoreBreakdown,
    SkillMatchResult,
)


class _LLMJudgeSchema(BaseModel):
    executive_summary: str
    strengths: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)
    ats_warnings: List[str] = Field(default_factory=list)
    rewrite_suggestions: List[str] = Field(default_factory=list)


def _build_deterministic_feedback(
    overall_score: float,
    breakdown: ScoreBreakdown,
    skill_analysis: SkillMatchResult,
    resume: ParsedResume,
    jd_req: JDRequirements,
    vector_result: Optional[VectorRetrievalResult] = None,
) -> AIFeedback:
    strengths: List[str] = []
    gaps: List[str] = []
    warnings: List[str] = []
    rewrites: List[str] = []

    if skill_analysis.matched_required_skills:
        top_matched = ", ".join(skill_analysis.matched_required_skills[:6])
        strengths.append(f"Strong alignment on core required skills: {top_matched}.")
    if skill_analysis.matched_preferred_skills:
        strengths.append(
            f"Includes preferred bonus skills: {', '.join(skill_analysis.matched_preferred_skills[:4])}."
        )
    if vector_result and vector_result.top_chunk_matches:
        top_chunk = vector_result.top_chunk_matches[0]
        strengths.append(
            f"Highest vector chunk match ({top_chunk.cosine_similarity:.2f} cosine) on Chunk #{top_chunk.resume_chunk_id}."
        )
    if resume.quantified_achievements_count >= 3:
        strengths.append(
            f"Good use of measurable impact ({resume.quantified_achievements_count} quantified metrics detected)."
        )
    if (
        jd_req.min_years_experience is not None
        and resume.estimated_years_experience is not None
        and resume.estimated_years_experience >= jd_req.min_years_experience
    ):
        strengths.append(
            f"Meets experience threshold (~{resume.estimated_years_experience} yrs vs {jd_req.min_years_experience}+ yrs required)."
        )
    if not strengths:
        strengths.append("Resume parsed and tokenized cleanly for ATS vector indexing.")

    if skill_analysis.missing_required_skills:
        missing_str = ", ".join(skill_analysis.missing_required_skills[:7])
        gaps.append(f"Missing required JD skills: {missing_str}.")
        rewrites.append(
            f"If you have hands-on experience with {skill_analysis.missing_required_skills[0]}, "
            f"add it to your Skills section and a quantified experience bullet."
        )
    if skill_analysis.missing_preferred_skills:
        gaps.append(
            f"Missing preferred skills that could boost ranking: {', '.join(skill_analysis.missing_preferred_skills[:4])}."
        )
    if breakdown.semantic_similarity_score < 55:
        gaps.append(
            "Low vector/contextual overlap with the job description; mirror exact domain phrasing from the JD."
        )
        rewrites.append(
            "Tailor your Professional Summary to mirror the target role title and top 3 responsibilities in the JD."
        )

    if not resume.contact.email:
        warnings.append("No email address detected in header.")
    if not resume.contact.github and not resume.contact.linkedin:
        warnings.append("Consider adding GitHub and LinkedIn URLs for AI/engineering roles.")
    if "experience" not in resume.sections:
        warnings.append("Standard 'Experience' section heading not detected; ATS parsers may misclassify roles.")
    if "skills" not in resume.sections:
        warnings.append("Standard 'Skills' section heading not detected.")
    if resume.quantified_achievements_count < 2:
        warnings.append("Few quantified metrics found; add numbers (%, latency ms, cost reduction, throughput).")
        rewrites.append(
            "Rewrite generic bullets using the XYZ formula: 'Built [X] using [Tech], reducing [latency/cost] by [Y%]'."
        )
    if resume.word_count < 200:
        warnings.append(f"Resume is very short ({resume.word_count} words); expand technical project details.")
    elif resume.word_count > 1200:
        warnings.append(f"Resume is lengthy ({resume.word_count} words); trim older or less relevant bullets.")

    role_label = jd_req.role_title or "the target role"
    summary = (
        f"Overall ATS score is {overall_score}/100 for {role_label}. "
        f"Matched {len(skill_analysis.matched_required_skills)} of "
        f"{len(skill_analysis.matched_required_skills) + len(skill_analysis.missing_required_skills)} "
        f"required skills with {breakdown.semantic_similarity_score}% hybrid vector+TF-IDF relevance."
    )

    return AIFeedback(
        mode="deterministic-nlp",
        llm_model=None,
        executive_summary=summary,
        strengths=strengths,
        gaps=gaps if gaps else ["No major skill gaps detected against the extracted JD requirements."],
        ats_warnings=warnings,
        rewrite_suggestions=rewrites if rewrites else ["Keep tailoring top bullets to the JD's highest-priority deliverables."],
    )


async def generate_ai_feedback(
    overall_score: float,
    breakdown: ScoreBreakdown,
    skill_analysis: SkillMatchResult,
    resume: ParsedResume,
    jd_text: str,
    jd_req: JDRequirements,
    vector_result: Optional[VectorRetrievalResult] = None,
) -> AIFeedback:
    """Generate structured AI Judge feedback via google-genai SDK if GEMINI_API_KEY is set, else deterministic NLP."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _build_deterministic_feedback(
            overall_score, breakdown, skill_analysis, resume, jd_req, vector_result
        )

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    rag_evidence = ""
    if vector_result and vector_result.top_chunk_matches:
        rag_evidence = "\n".join(
            f"- JD: {m.jd_requirement} | Best Resume Chunk #{m.resume_chunk_id} (cos={m.cosine_similarity}): {m.resume_excerpt}"
            for m in vector_result.top_chunk_matches
        )

    prompt = (
        "You are an expert AI Engineering Technical Recruiter and ATS Judge.\n"
        "Evaluate the candidate's resume against the Job Description using the pre-computed vector retrieval evidence and ATS metrics.\n"
        "Be specific, technical, and cite concrete gaps or rewrite suggestions.\n\n"
        f"ATS Score: {overall_score}/100\n"
        f"Breakdown: {breakdown.model_dump_json()}\n"
        f"Matched Required Skills: {skill_analysis.matched_required_skills}\n"
        f"Missing Required Skills: {skill_analysis.missing_required_skills}\n"
        f"Top Vector Chunk Matches:\n{rag_evidence}\n\n"
        f"Job Description:\n{jd_text[:3500]}\n\n"
        f"Resume Text:\n{resume.raw_text[:4500]}\n"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = await client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_LLMJudgeSchema,
                temperature=0.2,
            ),
        )
        parsed = json.loads(response.text)
        return AIFeedback(
            mode="gemini-llm",
            llm_model=model,
            executive_summary=parsed.get("executive_summary", ""),
            strengths=parsed.get("strengths", []),
            gaps=parsed.get("gaps", []),
            ats_warnings=parsed.get("ats_warnings", []),
            rewrite_suggestions=parsed.get("rewrite_suggestions", []),
        )
    except Exception:
        return _build_deterministic_feedback(
            overall_score, breakdown, skill_analysis, resume, jd_req, vector_result
        )
