"""
graph/state.py
--------------
The single TypedDict that flows through every LangGraph node.
Each node receives the full state and returns a dict of only the keys it changes.
LangGraph merges those changes into the running state automatically.
"""

from typing import TypedDict, List, Optional
from langchain_core.documents import Document


class GraphState(TypedDict):
    # ── Session context ──────────────────────────────────────────────────────
    session_id: str                        # MongoDB session identifier
    query: str                             # raw user query

    # ── Memory ───────────────────────────────────────────────────────────────
    chat_history: List[dict]               # last N turns loaded from MongoDB
                                           # [{"role": "user"|"assistant", "content": "..."}]

    # ── Query processing ─────────────────────────────────────────────────────
    needs_retrieval: bool                  # set by classify_query node
    rewritten_query: str                   # set by query_rewriter (HyDE / step-back)

    # ── Retrieval ────────────────────────────────────────────────────────────
    dense_docs: List[Document]             # from FAISS vector search
    sparse_docs: List[Document]            # from BM25 keyword search
    retrieved_docs: List[Document]         # merged by RRF

    # ── Post-processing ──────────────────────────────────────────────────────
    reranked_docs: List[Document]          # cross-encoder reranked
    needs_web_fallback: bool               # set by corrective_rag
    web_docs: List[Document]               # Tavily results (if fallback triggered)
    final_docs: List[Document]             # what generator actually uses

    # ── Output ───────────────────────────────────────────────────────────────
    answer: str
    sources: List[str]                     # source file names / URLs
