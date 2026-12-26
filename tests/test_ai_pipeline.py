"""Unit tests for BPE tokenization, chunking, and dense vector retrieval."""

from app.embeddings import embed_texts, run_vector_retrieval
from app.tokenizer import TOKENIZER_NAME, chunk_text_by_tokens, count_tokens


def test_bpe_tokenization_and_chunking():
    text = "Python FastAPI RAG Vector Databases Kubernetes " * 60
    tokens = count_tokens(text)
    assert TOKENIZER_NAME == "cl100k_base"
    assert tokens > 200

    chunks = chunk_text_by_tokens(text, chunk_size=120, overlap=20)
    assert len(chunks) >= 2
    assert all(c.token_count <= 120 for c in chunks)
    assert chunks[1].start_token == 100  # 120 - 20 overlap


def test_dense_embeddings_are_normalized(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    vecs, model_name, dim = embed_texts(
        [
            "Built RAG pipeline with FastAPI and Qdrant vector database",
            "Baked sourdough bread in a commercial bakery",
        ]
    )
    assert vecs.shape == (2, dim)
    assert model_name in {"local-dense-hash-256d", "gemini-embedding-001"}
    # L2 norm should be ~1.0
    norm0 = float((vecs[0] ** 2).sum() ** 0.5)
    assert abs(norm0 - 1.0) < 1e-4


def test_vector_retrieval_matches_relevant_chunk(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    resume_text = (
        "EXPERIENCE\n"
        + ("Managed restaurant inventory and staff scheduling. " * 25)
        + "\nAI PROJECTS\n"
        + "Architected a production RAG pipeline using FastAPI, Qdrant vector database, and BPE tokenization."
    )
    jd_text = (
        "Required Qualifications:\n"
        "- Build production RAG pipelines with FastAPI and vector databases.\n"
    )
    chunks = chunk_text_by_tokens(resume_text, chunk_size=80, overlap=15)
    result = run_vector_retrieval(resume_text, jd_text, chunks)
    assert result.num_indexed_chunks == len(chunks)
    assert len(result.top_chunk_matches) >= 1
    best_chunk = chunks[result.top_chunk_matches[0].resume_chunk_id]
    assert "RAG" in best_chunk.text and "FastAPI" in best_chunk.text
