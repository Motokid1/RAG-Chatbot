"""
graph/nodes/retrieval.py
------------------------
Four nodes covering the full hybrid retrieval pipeline:

  1. dense_retriever   - FAISS vector similarity search
  2. sparse_retriever  - BM25 keyword search (in-memory, rebuilt each call)
  3. rrf_merger        - Reciprocal Rank Fusion to merge both result lists
  4. reranker_node     - Cross-encoder reranking for final precision boost

CONCEPT: Fan-out pattern
  dense_retriever and sparse_retriever both read from state["rewritten_query"]
  independently. rrf_merger waits for both (LangGraph handles the sync).
"""

import os
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.db.vector_store import similarity_search
from app.graph.state import GraphState

load_dotenv()

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

_reranker: CrossEncoder | None = None

# In production you'd persist the BM25 corpus; here we rebuild from FAISS docs
# so you don't need a separate index file.
_bm25_corpus: list[Document] = []


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def set_bm25_corpus(docs: List[Document]) -> None:
    """Call this after ingesting documents so BM25 stays in sync."""
    global _bm25_corpus
    _bm25_corpus = docs


# ── Node 1: dense_retriever ──────────────────────────────────────────────────

async def dense_retriever(state: GraphState) -> dict:
    """
    CONCEPT: Dense retrieval
    Converts the query to a high-dimensional embedding vector and finds the
    K nearest document chunks in FAISS using cosine similarity.
    Good at: semantic meaning, paraphrases, conceptual queries.
    Bad at: exact keyword matching, rare terms.
    """
    query = state.get("rewritten_query") or state["query"]
    docs = similarity_search(query, k=8)
    return {"dense_docs": docs}


# ── Node 2: sparse_retriever ─────────────────────────────────────────────────

async def sparse_retriever(state: GraphState) -> dict:
    """
    CONCEPT: Sparse / keyword retrieval (BM25)
    Scores documents by term frequency + inverse document frequency.
    Good at: exact keywords, product codes, names, technical terms.
    Bad at: synonyms, paraphrases.

    BM25 complements dense retrieval — together they cover more ground.
    """
    query = state.get("rewritten_query") or state["query"]

    if not _bm25_corpus:
        return {"sparse_docs": []}

    tokenized_corpus = [doc.page_content.lower().split() for doc in _bm25_corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Return top-8 by BM25 score
    scored = sorted(
        zip(scores, _bm25_corpus), key=lambda x: x[0], reverse=True
    )[:8]
    docs = [doc for _, doc in scored]
    return {"sparse_docs": docs}


# ── Node 3: rrf_merger ───────────────────────────────────────────────────────

async def rrf_merger(state: GraphState) -> dict:
    """
    CONCEPT: Reciprocal Rank Fusion (RRF)
    Merges two ranked lists without needing scores to be on the same scale.

    Formula: RRF_score(doc) = Σ  1 / (k + rank_in_list)
    where k=60 is a smoothing constant (prevents top-ranked docs from
    dominating too much; 60 is the empirical sweet spot from the paper).

    Why it works:
    - A doc ranked #1 in dense and #3 in sparse gets a much higher combined
      score than one ranked #5 in both.
    - Scale-independent: BM25 scores (0-20) and cosine similarity (0-1)
      never need to be normalised.
    """
    k = 60
    dense_docs: List[Document] = state.get("dense_docs", [])
    sparse_docs: List[Document] = state.get("sparse_docs", [])

    # Build a content → Document map (deduplicate by content)
    doc_map: dict[str, Document] = {}
    scores: dict[str, float] = {}

    for rank, doc in enumerate(dense_docs):
        key = doc.page_content
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    for rank, doc in enumerate(sparse_docs):
        key = doc.page_content
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    # Sort by combined RRF score, keep top 8
    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:8]
    merged = [doc_map[k] for k in sorted_keys]

    return {"retrieved_docs": merged}


# ── Node 4: reranker_node ────────────────────────────────────────────────────

async def reranker_node(state: GraphState) -> dict:
    """
    CONCEPT: Cross-encoder reranking
    A bi-encoder (like FAISS) encodes query and document separately then
    compares vectors — fast but imprecise.
    A cross-encoder takes the (query, document) pair together and outputs
    a single relevance score — slower but much more accurate.

    Pipeline: cheap bi-encoder retrieves 8 candidates → cross-encoder
    picks the best 4. Best of both worlds.

    Model: ms-marco-MiniLM-L-6-v2 (tiny, fast, good quality)
    """
    query = state.get("rewritten_query") or state["query"]
    docs = state.get("retrieved_docs", [])

    if not docs:
        return {"reranked_docs": []}

    reranker = get_reranker()
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    top_docs = [doc for _, doc in ranked[:4]]

    return {"reranked_docs": top_docs}
