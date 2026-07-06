"""
db/vector_store.py
------------------
FAISS vector store wrapper.
- Singleton pattern so the index is loaded once at startup.
- Uses HuggingFace sentence-transformers for embeddings (no OpenAI key needed).
"""

from __future__ import annotations

import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./vector_store")

_embeddings: Optional[HuggingFaceEmbeddings] = None
_vector_store: Optional[FAISS] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vector_store() -> Optional[FAISS]:
    global _vector_store
    if _vector_store is None and os.path.exists(VECTOR_STORE_PATH):
        _vector_store = FAISS.load_local(
            VECTOR_STORE_PATH,
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    return _vector_store


def save_vector_store(store: FAISS) -> None:
    global _vector_store
    store.save_local(VECTOR_STORE_PATH)
    _vector_store = store


def add_documents(docs: List[Document]) -> FAISS:
    """Add documents to (or create) the FAISS index."""
    global _vector_store
    embeddings = get_embeddings()
    existing = get_vector_store()
    if existing is None:
        store = FAISS.from_documents(docs, embeddings)
    else:
        store = existing
        store.add_documents(docs)
    save_vector_store(store)
    return store


def similarity_search(query: str, k: int = 8) -> List[Document]:
    store = get_vector_store()
    if store is None:
        return []
    return store.similarity_search(query, k=k)
