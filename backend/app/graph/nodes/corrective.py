"""
graph/nodes/corrective.py
--------------------------
Corrective RAG (CRAG) node.

CONCEPT: Corrective RAG
After reranking, an LLM grades each retrieved document:
  - "yes" → document is relevant to the query
  - "no"  → document is off-topic

If fewer than 2 docs pass grading → fall back to Tavily web search.
This prevents the generator from hallucinating on irrelevant context.

Paper: "Corrective Retrieval Augmented Generation" (Yan et al. 2024)
"""

import os
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient

from app.graph.state import GraphState

load_dotenv()

_llm = None
_tavily = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
        )
    return _llm


def get_tavily():
    global _tavily
    if _tavily is None:
        _tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return _tavily


GRADER_SYSTEM = """You are a document relevance grader.
Given a user question and a document chunk, respond with exactly one word:
'yes' if the document is relevant to answering the question,
'no' if it is not relevant.
Do not explain. Output only: yes or no"""


async def grade_document(query: str, doc: Document) -> bool:
    """Grade a single document for relevance."""
    llm = get_llm()
    content = f"Question: {query}\n\nDocument:\n{doc.page_content[:800]}"
    response = await llm.ainvoke(
        [SystemMessage(content=GRADER_SYSTEM), HumanMessage(content=content)]
    )
    return "yes" in response.content.strip().lower()


async def corrective_rag(state: GraphState) -> dict:
    """
    Grade all reranked docs. If too few pass, trigger web search fallback.
    """
    query = state.get("rewritten_query") or state["query"]
    docs: List[Document] = state.get("reranked_docs", [])

    # Grade each doc concurrently (one at a time here to keep it readable)
    relevant_docs = []
    for doc in docs:
        is_relevant = await grade_document(query, doc)
        if is_relevant:
            relevant_docs.append(doc)

    # If we have enough relevant docs, use them directly
    if len(relevant_docs) >= 2:
        return {
            "final_docs": relevant_docs,
            "needs_web_fallback": False,
            "web_docs": [],
        }

    # ── Fallback: Tavily web search ──────────────────────────────────────────
    print(f"[CRAG] Only {len(relevant_docs)} relevant docs found. Falling back to web search.")
    try:
        tavily = get_tavily()
        results = tavily.search(query=query, max_results=4)
        web_docs = [
            Document(
                page_content=r.get("content", ""),
                metadata={"source": r.get("url", "web"), "title": r.get("title", "")},
            )
            for r in results.get("results", [])
        ]
        # Combine any relevant local docs with web results
        final = relevant_docs + web_docs
    except Exception as e:
        print(f"[CRAG] Tavily error: {e}")
        # Graceful degradation: use whatever we have
        final = docs  # fall back to ungraded reranked docs

    return {
        "final_docs": final[:4],
        "needs_web_fallback": True,
        "web_docs": web_docs if "web_docs" in locals() else [],
    }
