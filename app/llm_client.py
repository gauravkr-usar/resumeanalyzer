"""Resilient Gemini LLM helper with retry backoff and fallback model chain for 503/429 spikes."""

import asyncio
import json
import os
from typing import Any, List, Optional, Type

from google import genai
from google.genai import types
from pydantic import BaseModel

FALLBACK_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
]


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "HIGH DEMAND"))


async def generate_structured_json(
    api_key: str,
    prompt: str,
    schema: Type[BaseModel],
    primary_model: Optional[str] = None,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], str]:
    """Call Gemini with structured JSON schema, retrying transient 503/429s and falling back across models."""
    configured = primary_model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    candidates = [configured] + [m for m in FALLBACK_MODELS if m != configured]

    client = genai.Client(api_key=api_key)
    last_exc: Optional[Exception] = None

    for model_name in candidates:
        for attempt in range(2):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=temperature,
                    ),
                )
                return json.loads(response.text), model_name
            except Exception as exc:
                last_exc = exc
                if _is_transient_error(exc):
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                # Non-transient (e.g. 404 model not found) -> try next fallback model
                break

    assert last_exc is not None
    raise last_exc
