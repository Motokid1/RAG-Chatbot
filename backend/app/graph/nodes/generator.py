"""
graph/nodes/generator.py
------------------------
Final answer generation node.

Builds a grounded prompt from:
  - chat_history  (persistent memory from MongoDB)
  - final_docs    (post-CRAG context)
  - query         (original user question)

Uses streaming so FastAPI can forward tokens to the frontend via SSE.
"""

import os
from typing import AsyncGenerator

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.graph.state import GraphState

load_dotenv()

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.3,
            streaming=True,
        )
    return _llm


SYSTEM_PROMPT = """You are a helpful, accurate AI assistant.
Answer the user's question using ONLY the provided context documents.
If the context doesn't contain enough information, say so clearly — do not make things up.
Cite the source document name when referencing specific facts (e.g. [doc_name.pdf]).
Keep your answer concise and well-structured."""


def _build_context(state: GraphState) -> str:
    """Format retrieved documents into a context block."""
    docs = state.get("final_docs") or state.get("reranked_docs") or []
    if not docs:
        return "No relevant documents found."

    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", f"document_{i}")
        parts.append(f"[{source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def _build_messages(state: GraphState) -> list:
    """Construct the full message list: system + history + context + query."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Add chat history (last 6 turns to keep context window manageable)
    for turn in (state.get("chat_history") or [])[-6:]:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=turn["content"]))

    # Append context + current query
    context = _build_context(state)
    user_message = f"Context documents:\n{context}\n\nQuestion: {state['query']}"
    messages.append(HumanMessage(content=user_message))
    return messages


async def generator(state: GraphState) -> dict:
    """
    Non-streaming version — used when graph.invoke() is called directly.
    Returns the full answer as a string in the state.
    """
    llm = get_llm()
    messages = _build_messages(state)
    response = await llm.ainvoke(messages)
    answer = response.content

    docs = state.get("final_docs") or state.get("reranked_docs") or []
    sources = list({doc.metadata.get("source", "") for doc in docs if doc.metadata.get("source")})

    return {"answer": answer, "sources": sources}


async def generator_stream(state: GraphState) -> AsyncGenerator[str, None]:
    """
    Streaming version — used by FastAPI SSE endpoint.
    Yields text chunks as they arrive from Groq.
    """
    llm = get_llm()
    messages = _build_messages(state)

    full_answer = []
    async for chunk in llm.astream(messages):
        text = chunk.content
        if text:
            full_answer.append(text)
            yield text

    # After streaming, update state with the complete answer
    # (The SSE endpoint handles save_memory separately)
    state["answer"] = "".join(full_answer)
    docs = state.get("final_docs") or state.get("reranked_docs") or []
    state["sources"] = list(
        {doc.metadata.get("source", "") for doc in docs if doc.metadata.get("source")}
    )
