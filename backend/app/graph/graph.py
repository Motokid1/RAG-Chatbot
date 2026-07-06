"""
graph/graph.py
--------------
Assembles the full LangGraph StateGraph.

Node order:
  load_memory → classify_query ──┬→ query_rewriter → dense_retriever ──┐
                                  │                 → sparse_retriever ─→ rrf_merger
                                  │                                       → reranker
                                  │                                       → corrective_rag
                                  └→ generator (direct path, no retrieval)
                                         ↓
                                    save_memory → END

CONCEPT: Compiled graph
graph.compile() validates all edges and returns an executable Runnable.
You can call .invoke(), .ainvoke(), or .astream() on it.
"""

from langgraph.graph import END, StateGraph

from app.graph.nodes.corrective import corrective_rag
from app.graph.nodes.generator import generator
from app.graph.nodes.memory import load_memory, save_memory
from app.graph.nodes.query import classify_query, route_after_classify, query_rewriter
from app.graph.nodes.retrieval import (
    dense_retriever,
    reranker_node,
    rrf_merger,
    sparse_retriever,
)
from app.graph.state import GraphState


def build_graph():
    """Build and compile the LangGraph RAG pipeline."""
    g = StateGraph(GraphState)

    # ── Register nodes ───────────────────────────────────────────────────────
    g.add_node("load_memory",     load_memory)
    g.add_node("classify_query",  classify_query)
    g.add_node("query_rewriter",  query_rewriter)
    g.add_node("dense_retriever", dense_retriever)
    g.add_node("sparse_retriever",sparse_retriever)
    g.add_node("rrf_merger",      rrf_merger)
    g.add_node("reranker",        reranker_node)
    g.add_node("corrective_rag",  corrective_rag)
    g.add_node("generator",       generator)
    g.add_node("save_memory",     save_memory)

    # ── Entry point ──────────────────────────────────────────────────────────
    g.set_entry_point("load_memory")

    # ── Linear edges ─────────────────────────────────────────────────────────
    g.add_edge("load_memory", "classify_query")

    # ── Conditional branch: retrieve vs. direct answer ───────────────────────
    # CONCEPT: add_conditional_edges
    # route_after_classify returns "query_rewriter" or "generator"
    # LangGraph uses that string to look up the next node.
    g.add_conditional_edges(
        "classify_query",
        route_after_classify,
        {
            "query_rewriter": "query_rewriter",
            "generator": "generator",
        },
    )

    # ── Retrieval pipeline ───────────────────────────────────────────────────
    # CONCEPT: Fan-out
    # Both dense and sparse retrievers read from the same state independently.
    # LangGraph runs them and waits for both before rrf_merger executes.
    g.add_edge("query_rewriter",  "dense_retriever")
    g.add_edge("query_rewriter",  "sparse_retriever")
    g.add_edge("dense_retriever", "rrf_merger")
    g.add_edge("sparse_retriever","rrf_merger")

    g.add_edge("rrf_merger",      "reranker")
    g.add_edge("reranker",        "corrective_rag")
    g.add_edge("corrective_rag",  "generator")

    # ── Output pipeline ──────────────────────────────────────────────────────
    g.add_edge("generator",   "save_memory")
    g.add_edge("save_memory", END)

    return g.compile()


# Singleton — import this in FastAPI
rag_graph = build_graph()
