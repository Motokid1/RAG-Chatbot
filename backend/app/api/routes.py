"""
api/routes.py
-------------
FastAPI routes:
  POST   /sessions              - create a new chat session
  GET    /sessions              - list all sessions
  PATCH  /sessions/{id}         - rename a session
  DELETE /sessions/{id}         - delete session + its messages
  GET    /sessions/{id}/messages - fetch message history
  POST   /sessions/{id}/chat    - send a message (SSE streaming response)
  POST   /ingest                - upload and ingest a document
"""

import json
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.db.mongo import (
    add_message,
    create_session,
    delete_session,
    get_all_sessions,
    get_messages,
    get_session,
    rename_session,
)
from app.graph.graph import rag_graph
from app.graph.nodes.generator import generator_stream
from app.graph.state import GraphState
from app.ingest import ingest_file

router = APIRouter()


# ── Pydantic models ───────────────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    name: str = "New chat"


class RenameSessionRequest(BaseModel):
    name: str


class ChatRequest(BaseModel):
    query: str


# ── Session endpoints ─────────────────────────────────────────────────────────

@router.post("/sessions")
async def create_session_endpoint(body: CreateSessionRequest):
    session = await create_session(name=body.name)
    return {**session, "_id": str(session["_id"])}


@router.get("/sessions")
async def list_sessions():
    sessions = await get_all_sessions()
    return [
        {**s, "_id": str(s["_id"]),
         "created_at": s["created_at"].isoformat(),
         "updated_at": s["updated_at"].isoformat()}
        for s in sessions
    ]


@router.patch("/sessions/{session_id}")
async def rename_session_endpoint(session_id: str, body: RenameSessionRequest):
    await rename_session(session_id, body.name)
    return {"ok": True}


@router.delete("/sessions/{session_id}")
async def delete_session_endpoint(session_id: str):
    await delete_session(session_id)
    return {"ok": True}


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    msgs = await get_messages(session_id, limit=50)
    return msgs


# ── Chat endpoint (SSE streaming) ─────────────────────────────────────────────

@router.post("/sessions/{session_id}/chat")
async def chat(session_id: str, body: ChatRequest):
    """
    Runs the LangGraph pipeline up to (but not including) the generator,
    then streams the generator output via SSE.

    SSE format:
      data: {"type": "token",  "content": "Hello"}
      data: {"type": "done",   "sources": [...], "web_fallback": false}
      data: {"type": "error",  "message": "..."}
    """
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Save user message before running graph
    await add_message(session_id, "user", body.query)

    async def event_stream():
        try:
            # Build initial state
            initial_state: GraphState = {
                "session_id": session_id,
                "query": body.query,
                "chat_history": [],
                "needs_retrieval": True,
                "rewritten_query": body.query,
                "dense_docs": [],
                "sparse_docs": [],
                "retrieved_docs": [],
                "reranked_docs": [],
                "needs_web_fallback": False,
                "web_docs": [],
                "final_docs": [],
                "answer": "",
                "sources": [],
            }

            # Run all nodes EXCEPT generator + save_memory
            # We do this by running up to corrective_rag, then stream generator manually
            # Use the graph up to corrective_rag by invoking with a custom node stopper

            # Easier approach: run full graph except generator via node-by-node
            # We run the pipeline nodes manually for streaming control:
            from app.graph.nodes.memory import load_memory, save_memory
            from app.graph.nodes.query import classify_query, query_rewriter, route_after_classify
            from app.graph.nodes.retrieval import dense_retriever, sparse_retriever, rrf_merger, reranker_node
            from app.graph.nodes.corrective import corrective_rag

            state = dict(initial_state)

            # Execute pipeline nodes in order
            state.update(await load_memory(state))
            state.update(await classify_query(state))

            if route_after_classify(state) == "query_rewriter":
                state.update(await query_rewriter(state))
                dense_result, sparse_result = await dense_retriever(state), await sparse_retriever(state)
                state.update(dense_result)
                state.update(sparse_result)
                state.update(await rrf_merger(state))
                state.update(await reranker_node(state))
                state.update(await corrective_rag(state))

            # Stream generator output token by token
            full_answer = []
            async for token in generator_stream(state):
                full_answer.append(token)
                payload = json.dumps({"type": "token", "content": token})
                yield f"data: {payload}\n\n"

            state["answer"] = "".join(full_answer)
            state["sources"] = list({
                doc.metadata.get("source", "")
                for doc in (state.get("final_docs") or state.get("reranked_docs") or [])
                if doc.metadata.get("source")
            })

            # Persist assistant answer
            await save_memory(state)

            # Send done event
            done_payload = json.dumps({
                "type": "done",
                "sources": state["sources"],
                "web_fallback": state.get("needs_web_fallback", False),
            })
            yield f"data: {done_payload}\n\n"

        except Exception as e:
            error_payload = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Ingest endpoint ───────────────────────────────────────────────────────────

@router.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Upload and ingest a PDF, TXT, or DOCX file into the vector store."""
    allowed = {".pdf", ".txt", ".md", ".docx"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        chunk_count = ingest_file(tmp_path)
        return {"filename": file.filename, "chunks_indexed": chunk_count}
    finally:
        os.unlink(tmp_path)
