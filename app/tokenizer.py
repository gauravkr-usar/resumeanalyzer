"""BPE Tokenization and token-bounded overlapping chunking using tiktoken."""

from typing import List
import tiktoken
from pydantic import BaseModel

TOKENIZER_NAME = "cl100k_base"
_ENCODING = tiktoken.get_encoding(TOKENIZER_NAME)


class TokenChunk(BaseModel):
    chunk_id: int
    text: str
    token_count: int
    start_token: int
    end_token: int


class TokenizationStats(BaseModel):
    tokenizer: str
    resume_tokens: int
    jd_tokens: int
    chunk_count: int
    chunk_size_limit: int
    chunk_overlap: int


def count_tokens(text: str) -> int:
    """Count exact BPE tokens using cl100k_base."""
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def chunk_text_by_tokens(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40,
) -> List[TokenChunk]:
    """Split text into overlapping token-bounded chunks for vector embedding & RAG retrieval."""
    if not text or not text.strip():
        return []

    tokens = _ENCODING.encode(text)
    total = len(tokens)
    if total <= chunk_size:
        return [
            TokenChunk(
                chunk_id=0,
                text=text.strip(),
                token_count=total,
                start_token=0,
                end_token=total,
            )
        ]

    chunks: List[TokenChunk] = []
    step = max(1, chunk_size - overlap)
    chunk_id = 0
    for start in range(0, total, step):
        end = min(total, start + chunk_size)
        chunk_tokens = tokens[start:end]
        chunk_str = _ENCODING.decode(chunk_tokens).strip()
        if chunk_str:
            chunks.append(
                TokenChunk(
                    chunk_id=chunk_id,
                    text=chunk_str,
                    token_count=len(chunk_tokens),
                    start_token=start,
                    end_token=end,
                )
            )
            chunk_id += 1
        if end >= total:
            break
    return chunks
