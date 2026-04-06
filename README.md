# AI Professor - Operating Systems (RAG Tutor Backend)

Production-oriented FastAPI backend for a GATE OS AI tutor with hybrid retrieval, structured teaching output, PYQ retrieval, and weakness tracking.

## Backend Capabilities

- `POST /ask` with strict structured tutoring response.
- Teaching-mode generation with difficulty control: `beginner | gate | advanced`.
- Hybrid retrieval: FAISS semantic + BM25 keyword + score reranking + context filtering.
- PYQ retrieval from parsed PYQ corpus and concise solution generation.
- Static concept linking for related topics.
- Weakness tracking in SQLite (`user_progress` table).
- Answer verification layer before final response (grounding checks + regeneration path).

## Folder Layout

```text
backend/
|- api/
|  |- config.py
|  `- main.py
|- routes/
|  `- ask.py
|- services/
|  |- tutor_service.py
|  |- llm_client.py
|  |- prompt_templates.py
|  |- pyq_service.py
|  |- verification_service.py
|  |- progress_service.py
|  `- concept_service.py
|- rag/
|  |- rag_pipeline.py
|  `- hybrid_retriever.py
|- models/
|  |- schemas.py
|  `- domain.py
`- utils/
   |- bm25.py
   |- json_utils.py
   `- text.py
```

## Setup

From repo root:

```powershell
python -m pip install -r .\backend\requirements.txt
copy .\.env.example .\.env
```

## Environment Variables

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma:2b
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=gemma:2b
LLM_API_KEY=
LLM_TIMEOUT_SECONDS=80
APP_TOP_K=6
APP_RETRIEVAL_CANDIDATE_K=14
APP_RETRIEVAL_MIN_SCORE=0.12
PYQ_TOP_K=2
VERIFY_WITH_LLM=false
USER_PROGRESS_DB=data/processed/user_progress.db
BACKEND_CORS_ORIGINS=http://localhost:3000
```

For OpenAI/Groq, set:
- `LLM_PROVIDER=openai` or `LLM_PROVIDER=groq`
- `LLM_BASE_URL` and `LLM_API_KEY`
- `LLM_MODEL`

## Run API

```powershell
python -m uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

- `GET /health`
- `GET /test-llm`
- `POST /ask`
- `POST /mcq/submit`

### `POST /ask` Request

```json
{
  "question": "What is deadlock?",
  "level": "gate",
  "user_id": "student_101"
}
```

### `POST /ask` Response (schema)

```json
{
  "simple_explanation": "...",
  "technical_definition": "...",
  "analogy": "...",
  "diagram_explanation": "...",
  "mcqs": [
    {
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer": "A",
      "explanation": "...",
      "difficulty": "easy"
    },
    {
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer": "B",
      "explanation": "...",
      "difficulty": "easy"
    },
    {
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer": "C",
      "explanation": "...",
      "difficulty": "hard"
    }
  ],
  "common_mistakes": ["...", "..."],
  "pyqs": [
    {
      "year": "2018",
      "question": "...",
      "solution": "...",
      "topic": "Deadlock Prevention Avoidance Detection"
    }
  ],
  "related_concepts": ["Mutual Exclusion", "Resource Allocation Graph"],
  "follow_up": [
    "Generate more MCQs",
    "Deep explanation",
    "Practice PYQs"
  ]
}
```

### `POST /mcq/submit` Request

```json
{
  "user_id": "student_101",
  "topic": "deadlock",
  "is_correct": false
}
```

### `POST /mcq/submit` Response

```json
{
  "status": "updated",
  "suggestion": "You are weak in deadlock -> practice more"
}
```
