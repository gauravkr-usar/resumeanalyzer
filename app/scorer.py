"""Hybrid ATS scoring engine: Skill taxonomy, Dense Vector Embeddings + TF-IDF cosine, experience & readability."""

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set

from app.embeddings import VectorRetrievalResult
from app.models import (
    JDRequirements,
    ParsedResume,
    ScoreBreakdown,
    SkillMatchResult,
)

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "you", "your", "we", "our", "this", "they", "their", "have",
    "had", "can", "could", "should", "would", "may", "might", "must", "about",
    "into", "over", "such", "than", "then", "them", "these", "those", "who",
    "what", "when", "where", "which", "while", "how", "all", "any", "both", "each",
    "more", "most", "other", "some", "no", "nor", "not", "only", "own", "same",
    "so", "too", "very", "using", "use", "used", "work", "working", "experience",
    "role", "team", "ability", "strong", "skills", "looking", "join", "build",
}

WEIGHTS: Dict[str, float] = {
    "skills_match": 0.40,
    "semantic_similarity": 0.25,
    "experience_alignment": 0.20,
    "ats_readability": 0.15,
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9+#.\-/]*", text.lower())
    unigrams = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def compute_tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute TF-IDF cosine similarity (0..1) between two texts using unigrams + bigrams."""
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    vocab = set(tf_a.keys()) | set(tf_b.keys())

    vec_a: Dict[str, float] = {}
    vec_b: Dict[str, float] = {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf = math.log((2 + 1) / (df + 1)) + 1.0
        if term in tf_a:
            vec_a[term] = (1.0 + math.log(tf_a[term])) * idf
        if term in tf_b:
            vec_b[term] = (1.0 + math.log(tf_b[term])) * idf

    dot = sum(vec_a.get(t, 0.0) * vec_b.get(t, 0.0) for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def analyze_skills(resume: ParsedResume, jd: JDRequirements) -> tuple[SkillMatchResult, float]:
    """Compare resume skills against JD required & preferred skills."""
    resume_set = set(resume.skills_found)
    req_set = set(jd.required_skills)
    pref_set = set(jd.preferred_skills)

    matched_req = [s for s in jd.required_skills if s in resume_set]
    missing_req = [s for s in jd.required_skills if s not in resume_set]
    matched_pref = [s for s in jd.preferred_skills if s in resume_set]
    missing_pref = [s for s in jd.preferred_skills if s not in resume_set]
    extra = [s for s in resume.skills_found if s not in req_set and s not in pref_set]

    if not jd.required_skills and not jd.preferred_skills:
        skill_score = 70.0 if resume.skills_found else 30.0
        match_rate = 100.0 if resume.skills_found else 0.0
    elif jd.required_skills and jd.preferred_skills:
        req_ratio = len(matched_req) / len(jd.required_skills)
        pref_ratio = len(matched_pref) / len(jd.preferred_skills)
        skill_score = (0.75 * req_ratio + 0.25 * pref_ratio) * 100.0
        total_jd = len(jd.required_skills) + len(jd.preferred_skills)
        match_rate = ((len(matched_req) + len(matched_pref)) / total_jd) * 100.0
    elif jd.required_skills:
        req_ratio = len(matched_req) / len(jd.required_skills)
        skill_score = req_ratio * 100.0
        match_rate = skill_score
    else:
        pref_ratio = len(matched_pref) / len(jd.preferred_skills)
        skill_score = pref_ratio * 100.0
        match_rate = skill_score

    result = SkillMatchResult(
        matched_required_skills=matched_req,
        missing_required_skills=missing_req,
        matched_preferred_skills=matched_pref,
        missing_preferred_skills=missing_pref,
        extra_resume_skills=extra,
        match_rate_percent=round(match_rate, 1),
    )
    return result, round(min(100.0, max(0.0, skill_score)), 1)


def score_experience_alignment(resume: ParsedResume, jd: JDRequirements) -> float:
    """Score years of experience and education alignment."""
    score = 70.0

    if jd.min_years_experience is not None:
        if resume.estimated_years_experience is not None:
            ratio = resume.estimated_years_experience / max(0.5, jd.min_years_experience)
            if ratio >= 1.0:
                score = 100.0
            elif ratio >= 0.75:
                score = 80.0
            elif ratio >= 0.5:
                score = 60.0
            else:
                score = max(25.0, ratio * 90.0)
        else:
            score = 45.0
    elif resume.estimated_years_experience is not None:
        score = min(100.0, 65.0 + resume.estimated_years_experience * 7.0)

    if jd.education_requirements:
        if any(edu in resume.education_levels for edu in jd.education_requirements):
            score = min(100.0, score + 10.0)
        elif resume.education_levels:
            score = max(0.0, score - 5.0)
        else:
            score = max(0.0, score - 12.0)

    return round(min(100.0, max(0.0, score)), 1)


def score_ats_readability(resume: ParsedResume) -> float:
    """Score resume structure, contact completeness, metrics, and length."""
    score = 0.0

    if resume.contact.email:
        score += 10.0
    if resume.contact.phone:
        score += 5.0
    if resume.contact.github or resume.contact.linkedin:
        score += 10.0

    for sec, pts in [("experience", 15.0), ("skills", 10.0), ("education", 10.0)]:
        if sec in resume.sections:
            score += pts

    if resume.quantified_achievements_count >= 5:
        score += 25.0
    elif resume.quantified_achievements_count >= 2:
        score += 16.0
    elif resume.quantified_achievements_count >= 1:
        score += 8.0

    if 250 <= resume.word_count <= 1100:
        score += 15.0
    elif 150 <= resume.word_count <= 1500:
        score += 9.0
    else:
        score += 4.0

    return round(min(100.0, max(0.0, score)), 1)


def calculate_ats_score(
    resume: ParsedResume,
    jd_text: str,
    jd_req: JDRequirements,
    vector_result: Optional[VectorRetrievalResult] = None,
) -> tuple[float, str, ScoreBreakdown, SkillMatchResult]:
    """Compute overall weighted ATS score combining dense vector embeddings + TF-IDF + skills + structure."""
    skill_analysis, skills_score = analyze_skills(resume, jd_req)

    raw_tfidf = compute_tfidf_cosine_similarity(resume.raw_text, jd_text)
    tfidf_scaled = min(100.0, (raw_tfidf / 0.45) * 100.0)

    if vector_result is not None and vector_result.num_indexed_chunks > 0:
        avg_chunk_sim = (
            sum(m.cosine_similarity for m in vector_result.top_chunk_matches)
            / max(1, len(vector_result.top_chunk_matches))
        )
        # Blend document-level vector similarity and top-k chunk retrieval similarity
        vec_raw = 0.55 * vector_result.document_cosine_similarity + 0.45 * avg_chunk_sim
        vec_scaled = min(100.0, (vec_raw / 0.65) * 100.0)
        semantic_score = round(0.60 * vec_scaled + 0.40 * tfidf_scaled, 1)
    else:
        semantic_score = round(tfidf_scaled, 1)

    exp_score = score_experience_alignment(resume, jd_req)
    readability_score = score_ats_readability(resume)

    overall = (
        skills_score * WEIGHTS["skills_match"]
        + semantic_score * WEIGHTS["semantic_similarity"]
        + exp_score * WEIGHTS["experience_alignment"]
        + readability_score * WEIGHTS["ats_readability"]
    )
    overall = round(min(100.0, max(0.0, overall)), 1)

    if overall >= 80:
        verdict = "Strong Match"
    elif overall >= 65:
        verdict = "Good Match"
    elif overall >= 45:
        verdict = "Moderate Match"
    else:
        verdict = "Needs Tailoring"

    breakdown = ScoreBreakdown(
        skills_match_score=skills_score,
        semantic_similarity_score=semantic_score,
        experience_alignment_score=exp_score,
        ats_readability_score=readability_score,
        weights=WEIGHTS,
    )
    return overall, verdict, breakdown, skill_analysis
