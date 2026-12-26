const form = document.getElementById("analyze-form");
const fileInput = document.getElementById("resume-file");
const dropzone = document.getElementById("dropzone");
const selectedFileEl = document.getElementById("selected-file-name");
const jdInput = document.getElementById("job-description");
const analyzeBtn = document.getElementById("analyze-btn");
const loadSampleBtn = document.getElementById("load-sample-btn");
const statusEl = document.getElementById("status-message");
const resultsSection = document.getElementById("results-section");

const SAMPLE_RESUME = `ALEX RIVERA
alex.rivera@example.com | +1 (415) 555-0192 | https://github.com/alexrivera-ai | https://linkedin.com/in/alexrivera

SUMMARY
AI Engineer with 4+ years of experience building production LLM applications, RAG pipelines, and high-throughput FastAPI microservices.

TECHNICAL SKILLS
Python, FastAPI, Pydantic, PyTorch, LangChain, LangGraph, RAG, Vector Databases, Qdrant, pgvector, Embeddings, OpenAI API, Gemini API, Docker, PostgreSQL, Redis, GitHub Actions, OpenTelemetry, Pytest

EXPERIENCE
Senior AI Engineer | NovaScale AI | Jan 2023 - Present
- Architected a hybrid BM25 + dense vector RAG pipeline using FastAPI, Qdrant, and Gemini API, reducing retrieval latency by 42% (to 180ms) across 2M+ documents.
- Implemented structured outputs and automated LLM evaluation suites (Ragas), improving answer groundedness by 28% and cutting token costs by $14k/month.
- Containerized inference and API services with Docker and CI/CD via GitHub Actions.

Machine Learning Engineer | DataPulse | Jun 2021 - Dec 2022
- Built Python and Scikit-learn classification APIs in FastAPI serving 50k+ daily requests with 99.9% uptime.
- Fine-tuned transformer embeddings for domain-specific semantic search.

EDUCATION
B.S. in Computer Science, University of California
`;

const SAMPLE_JD = `Senior AI Engineer (LLM & FastAPI)

Responsibilities:
- Design and deploy production Generative AI, RAG, and AI Agent workflows using Python and FastAPI.
- Build scalable vector search pipelines with Vector Databases (Qdrant or Pinecone) and Embeddings.
- Implement LLM Evaluation frameworks, Guardrails, and OpenTelemetry observability.
- Optimize inference latency, Structured Outputs, and Pydantic validation layers.

Required Qualifications:
- 3+ years of experience in Python backend or AI/ML engineering.
- Strong experience with FastAPI, Docker, PostgreSQL, and REST APIs.
- Hands-on experience with RAG, Prompt Engineering, OpenAI API or Gemini API.
- Bachelor's degree in Computer Science or related field.

Preferred / Nice to have:
- Experience with Kubernetes, LangGraph, Fine-tuning (LoRA / QLoRA), and vLLM.
`;

function updateSelectedFileLabel(file) {
  if (!file) {
    selectedFileEl.hidden = true;
    selectedFileEl.textContent = "";
    return;
  }
  selectedFileEl.hidden = false;
  selectedFileEl.textContent = `Selected: ${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
}

fileInput.addEventListener("change", () => {
  updateSelectedFileLabel(fileInput.files[0]);
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("drag-over");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) {
    fileInput.files = e.dataTransfer.files;
    updateSelectedFileLabel(e.dataTransfer.files[0]);
  }
});

loadSampleBtn.addEventListener("click", () => {
  const blob = new Blob([SAMPLE_RESUME], { type: "text/plain" });
  const sampleFile = new File([blob], "alex_rivera_ai_engineer.txt", { type: "text/plain" });
  const dt = new DataTransfer();
  dt.items.add(sampleFile);
  fileInput.files = dt.files;
  updateSelectedFileLabel(sampleFile);
  jdInput.value = SAMPLE_JD;
  statusEl.textContent = "Loaded sample AI Engineer resume and job description.";
});

function renderChips(containerId, items, className, emptyText = "None") {
  const container = document.getElementById(containerId);
  container.replaceChildren();
  if (!items || items.length === 0) {
    const span = document.createElement("span");
    span.className = "chip chip-neutral";
    span.textContent = emptyText;
    container.appendChild(span);
    return;
  }
  for (const item of items) {
    const span = document.createElement("span");
    span.className = `chip ${className}`;
    span.textContent = item;
    container.appendChild(span);
  }
}

function renderList(listId, items, emptyText = "None") {
  const list = document.getElementById(listId);
  list.replaceChildren();
  const entries = items && items.length ? items : [emptyText];
  for (const text of entries) {
    const li = document.createElement("li");
    li.textContent = text;
    list.appendChild(li);
  }
}

function renderResults(data) {
  resultsSection.hidden = false;

  document.getElementById("overall-score").textContent = Math.round(data.overall_ats_score);
  document.getElementById("analysis-mode-badge").textContent = data.feedback.mode;
  document.getElementById("executive-summary").textContent = data.feedback.executive_summary;

  const verdictEl = document.getElementById("verdict-badge");
  verdictEl.textContent = data.verdict;
  verdictEl.className = "verdict-pill";
  if (data.overall_ats_score >= 80) verdictEl.classList.add("verdict-strong");
  else if (data.overall_ats_score >= 65) verdictEl.classList.add("verdict-good");
  else if (data.overall_ats_score >= 45) verdictEl.classList.add("verdict-moderate");
  else verdictEl.classList.add("verdict-low");

  const b = data.breakdown;
  const metrics = [
    ["prog-skills", "val-skills", b.skills_match_score],
    ["prog-semantic", "val-semantic", b.semantic_similarity_score],
    ["prog-exp", "val-exp", b.experience_alignment_score],
    ["prog-read", "val-read", b.ats_readability_score],
  ];
  for (const [progId, valId, score] of metrics) {
    document.getElementById(progId).value = score;
    document.getElementById(valId).textContent = `${score}%`;
  }

  const s = data.skill_analysis;
  renderChips("chips-matched-req", s.matched_required_skills, "chip-match", "No required skills matched");
  renderChips("chips-missing-req", s.missing_required_skills, "chip-missing", "None missing");
  renderChips("chips-matched-pref", s.matched_preferred_skills, "chip-match", "None matched");
  renderChips("chips-extra", s.extra_resume_skills, "chip-neutral", "None");

  const p = data.parsed_resume;
  const metaEl = document.getElementById("parsed-meta");
  metaEl.replaceChildren();
  const metaPairs = [
    ["File", `${p.filename} (${p.file_type.toUpperCase()})`],
    ["Word Count", `${p.word_count} words`],
    ["Est. Experience", p.estimated_years_experience !== null ? `${p.estimated_years_experience} yrs` : "Not detected"],
    ["Quantified Metrics", `${p.quantified_achievements_count} detected`],
    ["Email", p.contact.email || "Not found"],
    ["Education", p.education_levels.length ? p.education_levels.join(", ") : "Not detected"],
  ];
  for (const [label, value] of metaPairs) {
    const wrapper = document.createElement("div");
    wrapper.className = "meta-item";
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    wrapper.append(dt, dd);
    metaEl.appendChild(wrapper);
  }

  renderChips("chips-sections", Object.keys(p.sections), "chip-neutral", "No standard sections");

  const tok = data.tokenization;
  const vec = data.vector_retrieval;
  const pipeEl = document.getElementById("pipeline-meta");
  pipeEl.replaceChildren();
  const pipePairs = [
    ["BPE Tokenizer", tok.tokenizer],
    ["Resume / JD Tokens", `${tok.resume_tokens} / ${tok.jd_tokens}`],
    ["Indexed Chunks", `${tok.chunk_count} (${tok.chunk_size_limit} tok, ${tok.chunk_overlap} overlap)`],
    ["Embedding Model", vec.embedding_model],
    ["Vector Dimensions", `${vec.vector_dimensions}d`],
    ["Doc Cosine Sim", `${vec.document_cosine_similarity}`],
  ];
  for (const [label, value] of pipePairs) {
    const wrapper = document.createElement("div");
    wrapper.className = "meta-item";
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    wrapper.append(dt, dd);
    pipeEl.appendChild(wrapper);
  }

  const ragEl = document.getElementById("rag-evidence-list");
  ragEl.replaceChildren();
  if (!vec.top_chunk_matches || vec.top_chunk_matches.length === 0) {
    const empty = document.createElement("p");
    empty.className = "rag-excerpt";
    empty.textContent = "No chunk matches retrieved.";
    ragEl.appendChild(empty);
  } else {
    for (const m of vec.top_chunk_matches) {
      const card = document.createElement("div");
      card.className = "rag-item";

      const hdr = document.createElement("div");
      hdr.className = "rag-header";

      const req = document.createElement("span");
      req.className = "rag-req";
      req.textContent = m.jd_requirement;

      const scoreBadge = document.createElement("span");
      scoreBadge.className = "badge chip-match";
      scoreBadge.textContent = `Chunk #${m.resume_chunk_id} • cos ${m.cosine_similarity}`;

      hdr.append(req, scoreBadge);

      const excerpt = document.createElement("p");
      excerpt.className = "rag-excerpt";
      excerpt.textContent = m.resume_excerpt;

      card.append(hdr, excerpt);
      ragEl.appendChild(card);
    }
  }

  renderList("list-strengths", data.feedback.strengths);
  renderList("list-gaps", data.feedback.gaps);
  renderList("list-warnings", data.feedback.ats_warnings, "No ATS formatting warnings.");
  renderList("list-rewrites", data.feedback.rewrite_suggestions);

  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files.length) {
    statusEl.textContent = "Please select a resume file first.";
    return;
  }

  analyzeBtn.disabled = true;
  statusEl.textContent = "Parsing resume and calculating ATS score...";

  const body = new FormData();
  body.append("file", fileInput.files[0]);
  body.append("job_description", jdInput.value);

  try {
    const resp = await fetch("/api/analyze", { method: "POST", body });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Analysis failed.");
    }
    renderResults(data);
    statusEl.textContent = `Analysis complete: ${data.overall_ats_score}/100 (${data.verdict}).`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    analyzeBtn.disabled = false;
  }
});
