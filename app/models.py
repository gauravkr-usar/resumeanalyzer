"""Pydantic models for the AI Resume Analyzer & ATS Matcher."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from app.embeddings import VectorRetrievalResult
from app.tokenizer import TokenizationStats


class ContactInfo(BaseModel):
    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    links: List[str] = Field(default_factory=list)


class ParsedResume(BaseModel):
    filename: str
    file_type: str
    raw_text: str
    word_count: int
    token_count: int = 0
    contact: ContactInfo
    sections: Dict[str, str] = Field(default_factory=dict)
    skills_found: List[str] = Field(default_factory=list)
    estimated_years_experience: Optional[float] = None
    education_levels: List[str] = Field(default_factory=list)
    quantified_achievements_count: int = 0


class ScoreBreakdown(BaseModel):
    skills_match_score: float = Field(..., ge=0, le=100)
    semantic_similarity_score: float = Field(..., ge=0, le=100)
    experience_alignment_score: float = Field(..., ge=0, le=100)
    ats_readability_score: float = Field(..., ge=0, le=100)
    weights: Dict[str, float]


class SkillMatchResult(BaseModel):
    matched_required_skills: List[str] = Field(default_factory=list)
    missing_required_skills: List[str] = Field(default_factory=list)
    matched_preferred_skills: List[str] = Field(default_factory=list)
    missing_preferred_skills: List[str] = Field(default_factory=list)
    extra_resume_skills: List[str] = Field(default_factory=list)
    match_rate_percent: float = Field(..., ge=0, le=100)


class JDRequirements(BaseModel):
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    min_years_experience: Optional[float] = None
    education_requirements: List[str] = Field(default_factory=list)
    role_title: Optional[str] = None


class AIFeedback(BaseModel):
    mode: str
    llm_model: Optional[str] = None
    executive_summary: str
    strengths: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)
    ats_warnings: List[str] = Field(default_factory=list)
    rewrite_suggestions: List[str] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    overall_ats_score: float = Field(..., ge=0, le=100)
    verdict: str
    breakdown: ScoreBreakdown
    skill_analysis: SkillMatchResult
    parsed_resume: ParsedResume
    jd_requirements: JDRequirements
    tokenization: TokenizationStats
    vector_retrieval: VectorRetrievalResult
    feedback: AIFeedback
