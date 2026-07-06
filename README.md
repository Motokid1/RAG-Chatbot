# LangGraph RAG Chatbot

A full-stack chatbot that teaches you LangGraph through a production-quality RAG pipeline.

## What's inside

| Technique | Where | What you learn |
|---|---|---|
| LangGraph `StateGraph` | `graph/graph.py` | Node wiring, conditional edges, fan-out |
| Persistent memory | `nodes/memory.py` + MongoDB | Async Motor, session/message schema |
| Dense retrieval | `nodes/retrieval.py` | FAISS, HuggingFace embeddings |
| Sparse retrieval | `nodes/retrieval.py` | BM25Okapi, tokenised corpus |
| Reciprocal Rank Fusion | `nodes/retrieval.py` | Score merging without scale normalisation |
| Cross-encoder reranker | `nodes/retrieval.py` | Bi-encoder vs cross-encoder tradeoffs |
| Corrective RAG | `nodes/corrective.py` | LLM grading, Tavily web fallback |
| Query rewriting | `nodes/query.py` | Step-back prompting, pronoun resolution |
| SSE streaming | `api/routes.py` | Async generators, FastAPI StreamingResponse |
| Sessions sidebar | `frontend/src/components/` | React state, SSE client, optimistic UI |

---

## Project structure

```
langgraph-rag-chatbot/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app
│   │   ├── ingest.py                  # Document chunking + indexing
│   │   ├── api/routes.py              # All HTTP endpoints + SSE
│   │   ├── db/
│   │   │   ├── mongo.py               # Motor async client, CRUD helpers
│   │   │   └── vector_store.py        # FAISS singleton wrapper
│   │   └── graph/
│   │       ├── state.py               # GraphState TypedDict
│   │       ├── graph.py               # StateGraph assembly + compile
│   │       └── nodes/
│   │           ├── memory.py          # load_memory, save_memory
│   │           ├── query.py           # classify_query, query_rewriter
│   │           ├── retrieval.py       # dense, sparse, rrf, reranker
│   │           ├── corrective.py      # corrective_rag + Tavily
│   │           └── generator.py       # LLM answer + streaming
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api/client.js              # Fetch + SSE wrappers
│   │   └── components/
│   │       ├── SessionSidebar.jsx     # Sessions list, create/rename/delete
│   │       └── ChatWindow.jsx         # Streaming chat UI
│   ├── package.json
│   └── Dockerfile
└── docker-compose.yml
```

---

## Quick start (local, no Docker)

### 1. Backend

```bash
cd backend

# Copy and fill in your API keys
cp .env.example .env
# Edit .env: GROQ_API_KEY, TAVILY_API_KEY, MONGODB_URI

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload
# → http://localhost:8000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

### 3. MongoDB (if not already running)

```bash
# With Docker:
docker run -d -p 27017:27017 --name mongo mongo:7

# Or install MongoDB Community locally:
# https://www.mongodb.com/try/download/community
```

---

## Quick start (Docker Compose)

```bash
cp backend/.env.example backend/.env
# Edit backend/.env with your API keys

docker compose up --build
# Frontend → http://localhost:5173
# Backend  → http://localhost:8000
```

---

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/sessions` | Create a session `{ name }` |
| `GET` | `/api/sessions` | List all sessions |
| `PATCH` | `/api/sessions/{id}` | Rename `{ name }` |
| `DELETE` | `/api/sessions/{id}` | Delete session + messages |
| `GET` | `/api/sessions/{id}/messages` | Fetch message history |
| `POST` | `/api/sessions/{id}/chat` | Send message → SSE stream |
| `POST` | `/api/ingest` | Upload file (PDF/TXT/DOCX) |

### SSE event types

```jsonc
// Token chunk (fires many times per response)
{ "type": "token",  "content": "Hello" }

// Stream complete
{ "type": "done",   "sources": ["doc.pdf"], "web_fallback": false }

// Error
{ "type": "error",  "message": "..." }
```

---

## How the graph works

```
load_memory
    │
classify_query ──────────────────────────────────┐
    │ (needs retrieval)                           │ (chitchat)
query_rewriter                                   │
    ├──→ dense_retriever (FAISS)                  │
    └──→ sparse_retriever (BM25)                  │
              │                                  │
          rrf_merger (Reciprocal Rank Fusion)     │
              │                                  │
          reranker (cross-encoder)               │
              │                                  │
          corrective_rag ──[fallback]──→ Tavily   │
              │                                  │
          generator ◄────────────────────────────┘
              │
          save_memory
              │
             END
```

---

## Learning exercises (do these in order)

1. **Add a node**: Insert a `summarise_context` node between `corrective_rag` and `generator` that summarises the docs if there are more than 3.
2. **Add a conditional edge**: Route to a `small_talk_handler` node for casual messages instead of using the generator.
3. **Parallelise grading**: In `corrective_rag`, use `asyncio.gather()` to grade all docs concurrently instead of sequentially.
4. **Persist the FAISS index per session**: Modify `vector_store.py` to shard indexes by session_id.
5. **Add streaming to the graph**: Use `graph.astream_events()` instead of manually executing nodes in the SSE endpoint.
6. **Add LangSmith tracing**: Set `LANGSMITH_API_KEY` and `LANGCHAIN_TRACING_V2=true` — get a visual trace of every graph run for free.

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✓ | — | Groq API key |
| `TAVILY_API_KEY` | ✓ | — | Tavily search API key |
| `MONGODB_URI` | — | `mongodb://localhost:27017` | MongoDB connection string |
| `MONGODB_DB` | — | `rag_chatbot` | Database name |
| `EMBED_MODEL` | — | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `RERANKER_MODEL` | — | `ms-marco-MiniLM-L-6-v2` | Cross-encoder model |
| `VECTOR_STORE_PATH` | — | `./vector_store` | FAISS index directory |
| `CORS_ORIGINS` | — | `http://localhost:5173` | Allowed CORS origins |
