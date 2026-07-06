"""
graph/nodes/query.py
---------------------
Two nodes:
  1. classify_query  - decide if RAG retrieval is needed or it's just chitchat
  2. query_rewriter  - rewrite the query for better retrieval (HyDE style)

CONCEPT: Conditional edges in LangGraph.
The router function returns a string that maps to the next node name.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import GraphState

load_dotenv()

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
        )
    return _llm


# ── Node: classify_query ─────────────────────────────────────────────────────

async def classify_query(state: GraphState) -> dict:
    """
    Uses LLM to decide: does this query need document retrieval?
    Simple chitchat → skip retrieval, go straight to generator.
    """
    llm = get_llm()
    system = (
        "You are a query classifier. Respond with exactly one word: "
        "'retrieve' if the user query requires looking up specific documents or facts, "
        "'direct' if it is casual conversation, greetings, or general knowledge."
    )
    response = await llm.ainvoke(
        [SystemMessage(content=system), HumanMessage(content=state["query"])]
    )
    decision = response.content.strip().lower()
    needs = "retrieve" in decision
    return {"needs_retrieval": needs, "rewritten_query": state["query"]}


def route_after_classify(state: GraphState) -> str:
    """
    CONCEPT: This is a router function — returned string = next node name.
    Used in: graph.add_conditional_edges("classify_query", route_after_classify, {...})
    """
    return "query_rewriter" if state.get("needs_retrieval") else "generator"


# ── Node: query_rewriter ─────────────────────────────────────────────────────

async def query_rewriter(state: GraphState) -> dict:
    """
    Rewrites the user query to be more retrieval-friendly.

    Technique used: Step-back prompting
    - Generalises a specific question to a broader concept
    - Helps retrieve more relevant background documents

    Alternative (HyDE - Hypothetical Document Embeddings):
    - Generate a fake "ideal answer" and embed that instead of the query
    - Great for academic/technical corpora
    """
    llm = get_llm()

    # Build context from recent history for better rewriting
    history_text = ""
    if state.get("chat_history"):
        last_turns = state["chat_history"][-4:]  # last 2 pairs
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in last_turns
        )

    system = """You are a query rewriting expert. Given a user question (and optional chat history),
rewrite the query to be more explicit and retrieval-friendly.
- Resolve pronouns using chat history context (e.g. "it" → the actual subject)
- Make implicit context explicit
- Output ONLY the rewritten query, nothing else."""

    user_content = f"Chat history:\n{history_text}\n\nOriginal query: {state['query']}" if history_text else state["query"]

    response = await llm.ainvoke(
        [SystemMessage(content=system), HumanMessage(content=user_content)]
    )
    rewritten = response.content.strip()
    return {"rewritten_query": rewritten}
