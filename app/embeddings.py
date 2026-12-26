"""Dense vector embeddings and in-memory NumPy vector index for RAG-style resume-to-JD matching."""

import hashlib
import os
import re
from typing import List, Tuple

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.tokenizer import TokenChunk

LOCAL_EMBED_DIM = 256
GEMINI_EMBED_DIM = 768


class ChunkMatchEvidence(BaseModel):
    jd_requirement: str
    resume_chunk_id: int
    resume_excerpt: str
    cosine_similarity: float
    token_count: int


class VectorRetrievalResult(BaseModel):
    embedding_model: str
    vector_dimensions: int
    num_indexed_chunks: int
    document_cosine_similarity: float
    top_chunk_matches: List[ChunkMatchEvidence]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def _local_hash_embed(texts: List[str], dim: int = LOCAL_EMBED_DIM) -> np.ndarray:
    """Deterministic 256-dim dense vector embedding using signed feature hashing over word + char n-grams."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        lower = text.lower()
        words = re.findall(r"[a-z0-9][a-z0-9+#.\-/]*", lower)
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        char_grams: List[str] = []
        for w in words:
            padded = f"<{w}>"
            if len(padded) >= 4:
                char_grams.extend(padded[i : i + 4] for i in range(len(padded) - 3))

        features = [(w, 1.5) for w in words] + [(b, 2.0) for b in bigrams] + [(c, 0.5) for c in char_grams]
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 8) & 1) else -1.0
            mat[row_idx, bucket] += sign * weight
    return _l2_normalize(mat)


def embed_texts(texts: List[str], require_api_key: bool = False) -> Tuple[np.ndarray, str, int]:
    """Embed a batch of texts using Gemini Embeddings (gemini-embedding-001)."""
    if not texts:
        return np.zeros((0, GEMINI_EMBED_DIM), dtype=np.float32), "gemini-embedding-001", GEMINI_EMBED_DIM

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        if require_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for vector embeddings.")
        vectors = _local_hash_embed(texts, dim=LOCAL_EMBED_DIM)
        return vectors, "local-dense-hash-256d", LOCAL_EMBED_DIM

    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=GEMINI_EMBED_DIM),
    )
    vectors = np.array([e.values for e in resp.embeddings], dtype=np.float32)
    return _l2_normalize(vectors), "gemini-embedding-001", vectors.shape[1]


def _extract_jd_queries(jd_text: str, max_queries: int = 5) -> List[str]:
    lines = [re.sub(r"^[\s\-•*]+", "", ln).strip() for ln in jd_text.splitlines()]
    candidates = [ln for ln in lines if 25 <= len(ln) <= 220]
    if not candidates:
        return [jd_text[:400].strip()]
    return candidates[:max_queries]


def run_vector_retrieval(
    resume_text: str,
    jd_text: str,
    chunks: List[TokenChunk],
    require_api_key: bool = False,
) -> VectorRetrievalResult:
    """Index resume token chunks in a NumPy vector store and retrieve top matches for JD requirements."""
    if not chunks:
        return VectorRetrievalResult(
            embedding_model="gemini-embedding-001" if require_api_key else "local-dense-hash-256d",
            vector_dimensions=GEMINI_EMBED_DIM if require_api_key else LOCAL_EMBED_DIM,
            num_indexed_chunks=0,
            document_cosine_similarity=0.0,
            top_chunk_matches=[],
        )

    jd_queries = _extract_jd_queries(jd_text, max_queries=5)
    chunk_texts = [c.text for c in chunks]

    # Single batched embedding call for [full_resume, full_jd, ...chunks, ...jd_queries]
    all_texts = [resume_text[:4000], jd_text[:4000]] + chunk_texts + jd_queries
    all_vecs, model_name, dim = embed_texts(all_texts, require_api_key=require_api_key)

    resume_vec = all_vecs[0]
    jd_vec = all_vecs[1]
    chunk_matrix = all_vecs[2 : 2 + len(chunks)]
    query_matrix = all_vecs[2 + len(chunks) :]

    doc_sim = float(np.clip(np.dot(resume_vec, jd_vec), 0.0, 1.0))

    # Vectorized cosine similarity: (num_queries, num_chunks)
    sim_matrix = query_matrix @ chunk_matrix.T
    evidence: List[ChunkMatchEvidence] = []
    for q_idx, query in enumerate(jd_queries):
        best_chunk_idx = int(np.argmax(sim_matrix[q_idx]))
        best_score = float(np.clip(sim_matrix[q_idx, best_chunk_idx], 0.0, 1.0))
        matched_chunk = chunks[best_chunk_idx]
        excerpt = matched_chunk.text.replace("\n", " ")[:180]
        if len(matched_chunk.text) > 180:
            excerpt += "..."
        evidence.append(
            ChunkMatchEvidence(
                jd_requirement=query,
                resume_chunk_id=matched_chunk.chunk_id,
                resume_excerpt=excerpt,
                cosine_similarity=round(best_score, 3),
                token_count=matched_chunk.token_count,
            )
        )

    evidence.sort(key=lambda e: e.cosine_similarity, reverse=True)

    return VectorRetrievalResult(
        embedding_model=model_name,
        vector_dimensions=dim,
        num_indexed_chunks=len(chunks),
        document_cosine_similarity=round(doc_sim, 3),
        top_chunk_matches=evidence,
    )
