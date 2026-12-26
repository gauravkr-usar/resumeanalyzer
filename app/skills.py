"""AI Engineering & Software Engineering skill taxonomy and JD requirement extractor."""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from app.models import JDRequirements

# Canonical skill -> list of aliases / regex-safe terms
SKILL_TAXONOMY: Dict[str, List[str]] = {
    # AI / ML / LLM Engineering
    "Python": ["python", "py"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "tf"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Transformers": ["transformers", "huggingface transformers"],
    "Hugging Face": ["hugging face", "huggingface", "hf"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "LlamaIndex": ["llamaindex", "llama index", "gpt index"],
    "RAG": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "Vector Databases": ["vector database", "vector databases", "vector db", "vectordb", "vector store"],
    "Embeddings": ["embeddings", "embedding", "text embeddings", "dense retrieval"],
    "Fine-tuning": ["fine-tuning", "fine tuning", "finetuning", "sft", "supervised fine-tuning"],
    "LoRA / QLoRA": ["lora", "qlora", "peft"],
    "Prompt Engineering": ["prompt engineering", "prompting", "few-shot", "chain-of-thought", "cot"],
    "Structured Outputs": ["structured output", "structured outputs", "json mode", "function calling", "tool calling"],
    "AI Agents": ["ai agents", "ai agent", "agentic", "multi-agent", "autonomous agents"],
    "MCP": ["mcp", "model context protocol"],
    "LLM Evaluation": ["llm eval", "llm evaluation", "evals", "ragas", "deepeval", "trulens"],
    "Guardrails": ["guardrails", "nemo guardrails", "guardrails ai"],
    "OpenAI API": ["openai", "openai api", "gpt-4", "gpt-4o"],
    "Gemini API": ["gemini", "gemini api", "google-genai", "vertex ai"],
    "Anthropic Claude": ["anthropic", "claude"],
    "vLLM": ["vllm"],
    "Ollama": ["ollama"],
    "ONNX": ["onnx", "onnx runtime"],
    "MLflow": ["mlflow"],
    "Weights & Biases": ["weights & biases", "wandb", "w&b"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision", "opencv", "yolo"],
    "Deep Learning": ["deep learning", "neural networks", "neural network"],
    "Machine Learning": ["machine learning", "ml"],
    "Generative AI": ["generative ai", "genai", "gen ai", "llm", "llms", "large language models"],
    # Vector stores & search
    "Pinecone": ["pinecone"],
    "Weaviate": ["weaviate"],
    "Qdrant": ["qdrant"],
    "ChromaDB": ["chromadb", "chroma"],
    "FAISS": ["faiss"],
    "pgvector": ["pgvector"],
    "Elasticsearch": ["elasticsearch", "opensearch"],
    "BM25": ["bm25", "hybrid search"],
    # Backend & APIs
    "FastAPI": ["fastapi"],
    "Pydantic": ["pydantic"],
    "Uvicorn": ["uvicorn", "gunicorn"],
    "Flask": ["flask"],
    "Django": ["django"],
    "Node.js": ["node.js", "nodejs", "express.js"],
    "TypeScript": ["typescript"],
    "JavaScript": ["javascript", "js"],
    "REST API": ["rest api", "restful", "rest apis", "openapi", "swagger"],
    "GraphQL": ["graphql"],
    "gRPC": ["grpc"],
    "WebSockets": ["websocket", "websockets"],
    "Asyncio": ["asyncio", "async/await", "asynchronous"],
    "Celery": ["celery"],
    "Redis": ["redis"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo"],
    "SQL": ["sql", "sqlite", "mysql"],
    "SQLAlchemy": ["sqlalchemy"],
    # Cloud, MLOps & Infra
    "Docker": ["docker", "dockerfile", "containerization"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "sagemaker", "bedrock", "ec2", "s3", "lambda"],
    "GCP": ["gcp", "google cloud", "cloud run", "gke"],
    "Azure": ["azure", "azure openai", "azure ml"],
    "Terraform": ["terraform", "iac"],
    "CI/CD": ["ci/cd", "github actions", "gitlab ci", "jenkins"],
    "Linux": ["linux", "bash", "shell scripting"],
    "Git": ["git", "github", "gitlab"],
    "OpenTelemetry": ["opentelemetry", "otel", "observability", "langfuse", "langsmith"],
    "Prometheus": ["prometheus", "grafana"],
    "Ray": ["ray", "ray serve"],
    "Airflow": ["airflow", "prefect", "dagster"],
    # Data
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Polars": ["polars"],
    "Apache Spark": ["spark", "pyspark", "apache spark"],
    "Kafka": ["kafka"],
    # Frontend
    "React": ["react", "reactjs", "react.js"],
    "Next.js": ["next.js", "nextjs"],
    "HTML/CSS": ["html", "html5", "css", "css3", "tailwind"],
}

# Precompile regex patterns for fast, accurate word-boundary matching
_COMPILED_PATTERNS: List[Tuple[str, re.Pattern]] = []
for canonical, aliases in SKILL_TAXONOMY.items():
    escaped = [re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)]
    # Use custom boundary so symbols like c++, node.js, ci/cd, w&b match cleanly
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    _COMPILED_PATTERNS.append((canonical, pattern))


def extract_skills(text: str) -> List[str]:
    """Extract canonical skills present in the given text."""
    if not text:
        return []
    found: List[str] = []
    for canonical, pattern in _COMPILED_PATTERNS:
        if pattern.search(text):
            found.append(canonical)
    return found


def extract_jd_requirements(jd_text: str) -> JDRequirements:
    """Parse a Job Description into required/preferred skills, min years, and education."""
    lines = [line.strip() for line in jd_text.splitlines() if line.strip()]
    role_title: Optional[str] = None
    if lines:
        first_line = lines[0]
        if len(first_line) <= 90 and not first_line.endswith("."):
            role_title = re.sub(r"^(job title|role|position)\s*:\s*", "", first_line, flags=re.I)

    # Split JD into required vs preferred sections/sentences
    preferred_chunks: List[str] = []
    required_chunks: List[str] = []
    in_preferred_section = False

    preferred_header_re = re.compile(
        r"\b(preferred|nice to have|bonus|good to have|plus|optional)\b", re.IGNORECASE
    )
    required_header_re = re.compile(
        r"\b(required|requirements|must have|qualifications|what you bring|responsibilities|skills)\b",
        re.IGNORECASE,
    )

    for line in lines:
        is_short_header = len(line) < 70 and (line.endswith(":") or line.startswith("#") or line.isupper() or len(line.split()) <= 5)
        if is_short_header and preferred_header_re.search(line):
            in_preferred_section = True
            preferred_chunks.append(line)
            continue
        if is_short_header and required_header_re.search(line):
            in_preferred_section = False
            required_chunks.append(line)
            continue

        if in_preferred_section or re.search(r"\b(nice to have|preferred|bonus|a plus)\b", line, re.I):
            preferred_chunks.append(line)
        else:
            required_chunks.append(line)

    req_text = "\n".join(required_chunks)
    pref_text = "\n".join(preferred_chunks)

    required_skills = extract_skills(req_text)
    preferred_skills = [s for s in extract_skills(pref_text) if s not in required_skills]

    # Fallback: if JD had no clear split and required_skills is empty, treat all extracted skills as required
    if not required_skills and preferred_skills:
        required_skills = preferred_skills
        preferred_skills = []

    # Extract minimum years of experience
    years_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:to\s*\d+\s*)?(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
        jd_text,
        flags=re.IGNORECASE,
    )
    min_years: Optional[float] = None
    if years_matches:
        parsed_years = [float(y) for y in years_matches if 0 < float(y) <= 25]
        if parsed_years:
            min_years = min(parsed_years)

    # Extract education requirements
    edu_reqs: List[str] = []
    edu_patterns = [
        ("PhD", r"\b(ph\.?d|doctorate)\b"),
        ("Master's", r"\b(master'?s|m\.?s\.?|m\.?tech|mba)\b"),
        ("Bachelor's", r"\b(bachelor'?s|b\.?s\.?|b\.?tech|b\.?e\.?|undergraduate degree)\b"),
    ]
    for label, pat in edu_patterns:
        if re.search(pat, jd_text, re.IGNORECASE):
            edu_reqs.append(label)

    return JDRequirements(
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        min_years_experience=min_years,
        education_requirements=edu_reqs,
        role_title=role_title,
    )


async def extract_jd_requirements_with_llm(
    jd_text: str,
    api_key: str,
    model: Optional[str] = None,
) -> JDRequirements:
    """Extract structured JD requirements (required/preferred skills, years, education) using Gemini LLM."""
    llm_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    client = genai.Client(api_key=api_key)

    prompt = (
        "Extract structured hiring requirements from this Job Description.\n"
        "Separate required_skills from preferred_skills (nice-to-have/bonus).\n"
        "Use canonical skill names (e.g. Python, FastAPI, RAG, Vector Databases, Docker, Kubernetes).\n\n"
        f"Job Description:\n{jd_text[:8000]}"
    )

    response = await client.aio.models.generate_content(
        model=llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=JDRequirements,
            temperature=0.0,
        ),
    )
    return JDRequirements(**json.loads(response.text))
