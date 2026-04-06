# AI Professor OS

AI Professor OS is a full-stack, retrieval-augmented AI tutor for GATE Operating Systems.
It is designed as a production-ready learning system, not just a chatbot.

## Vision

Build the most useful GATE OS tutor in India by combining:
- reliable grounded answers from your own study corpus
- adaptive teaching by level (`beginner`, `gate`, `advanced`)
- MCQ and PYQ practice loops
- weakness tracking for targeted revision

## What Makes It Different

- strict structured tutor response from backend (`/ask`)
- hybrid retrieval (semantic + keyword + reranking + filtering)
- PYQ retrieval with topic linking and generated concise solutions
- verification layer before returning answers
- user progress tracking in SQLite (`user_progress`)
- full-stack local setup for fast iteration with collaborators

## Tech Stack

- Backend: FastAPI, Pydantic, Python
- Retrieval: FAISS + BM25
- LLM providers: Ollama, OpenAI-compatible, Groq-compatible
- Frontend: Next.js + React + TypeScript
- Storage: JSON datasets + SQLite for progress

## Project Structure

```text
ai-professor-os/
|- backend/
|  |- api/                 # app config + FastAPI entrypoint
|  |- routes/              # /ask, /mcq/submit
|  |- services/            # tutor orchestration, llm, pyq, verification, progress
|  |- rag/                 # indexing + hybrid retrieval
|  |- models/              # pydantic/domain models
|  `- utils/               # bm25, text, json helpers
|- frontend/               # Next.js app
|- data/
|  |- raw/                 # source content (books, pyqs, notes)
|  `- processed/           # chunks, index, mappings, parsed pyq dataset, db
|- .env.example
`- README.md
```

## Quick Start (For New Contributors)

Run from repo root (`ai-professor-os`).

1. Clone and install dependencies

```powershell
git clone https://github.com/Srikarcj/Dream-Proj.git
cd Dream-Proj
python -m pip install -r .\backend\requirements.txt
cd .\frontend
npm install
cd ..
```

2. Configure environment

```powershell
copy .\.env.example .\.env
```

3. Start services in 3 terminals

Terminal A (Ollama)
```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OLLAMA_NUM_PARALLEL="1"
$env:OLLAMA_MAX_LOADED_MODELS="1"
$env:OLLAMA_KEEP_ALIVE="0"
ollama pull qwen2.5:0.5b
ollama serve
```

Terminal B (Backend)
```powershell
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
```

Terminal C (Frontend)
```powershell
cd .\frontend
npm run dev
```

4. Open apps
- Frontend: `http://localhost:3000`
- Backend health: `http://localhost:8000/health`
- Backend docs: `http://localhost:8000/docs`

## Environment Variables

Use `.env.example` as default reference.

```env
LLM_PROVIDER=ollama

# Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:0.5b
OLLAMA_NUM_CTX=2048
OLLAMA_NUM_PREDICT=700
OLLAMA_NUM_THREAD=2

# Generic LLM
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=qwen2.5:0.5b
LLM_API_KEY=
LLM_TIMEOUT_SECONDS=80

# Retrieval / RAG
APP_TOP_K=6
APP_RETRIEVAL_CANDIDATE_K=14
APP_RETRIEVAL_MIN_SCORE=0.12
PYQ_TOP_K=2

# Verification + progress
VERIFY_WITH_LLM=false
USER_PROGRESS_DB=data/processed/user_progress.db

# Frontend CORS
BACKEND_CORS_ORIGINS=http://localhost:3000
```

## Data Pipeline

If you update source PDFs/notes, rebuild processed artifacts:

```powershell
python .\backend\rag\extract_raw_text.py --project-root .
python .\backend\rag\clean_os_data.py --project-root .
python .\backend\rag\chunk_os_data.py --project-root .
python .\backend\rag\rag_pipeline.py --project-root . create-index
```

## API Contract

### `POST /ask`

Request:

```json
{
  "question": "What is deadlock?",
  "level": "gate",
  "user_id": "student_101"
}
```

Response keys:
- `simple_explanation`
- `technical_definition`
- `analogy`
- `diagram_explanation`
- `mcqs` (exactly 3)
- `common_mistakes`
- `pyqs`
- `related_concepts`
- `follow_up`

### `POST /mcq/submit`

Request:

```json
{
  "user_id": "student_101",
  "topic": "deadlock",
  "is_correct": false
}
```

Response:

```json
{
  "status": "updated",
  "suggestion": "You are weak in deadlock -> practice more"
}
```

## End-to-End Demo Flow

1. Ask concept in frontend with selected difficulty level.
2. Backend performs hybrid retrieval and reranking.
3. LLM generates strict structured teaching response.
4. Verification layer checks grounding.
5. PYQs and related concepts are attached.
6. User progress is updated and follow-up suggestions are returned.

## Contribution Workflow

1. Create branch

```powershell
git checkout -b feat/your-feature-name
```

2. Make changes and test locally.
3. Commit and push

```powershell
git add -A
git commit -m "feat: short message"
git push -u origin feat/your-feature-name
```

4. Open PR with:
- what changed
- why it changed
- sample request/response
- screenshots if UI touched

## Quality Checklist Before PR

- backend starts without errors
- frontend loads and can call `/ask`
- no secrets committed (`.env` must never be pushed)
- response still follows strict schema
- no breaking changes to API contract without README update

## Troubleshooting

- `422 Unprocessable Entity`: frontend payload mismatch; ensure it sends `question`, `level`, `user_id`.
- `503 LLM backend unreachable`: start `ollama serve` or fix `LLM_BASE_URL`.
- slow responses on low RAM: use smaller model and keep `OLLAMA_NUM_PARALLEL=1`.
- CORS errors: check `BACKEND_CORS_ORIGINS`.

## Roadmap (Top 1% Push)

- add authenticated multi-user dashboards
- add PYQ answer validation and scoring analytics
- add topic-wise performance heatmap and adaptive test generation
- add benchmark suite (hallucination, precision, latency)
- add deployment stack (Docker + CI + cloud inference options)
- add multilingual tutor mode (English + Hindi)

## License and Notes

Use this project responsibly for educational use.
Do not commit private data, copyrighted raw PDFs, or secrets.
