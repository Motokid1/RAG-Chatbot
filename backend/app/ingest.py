"""
ingest.py
---------
Document ingestion pipeline.
Supports PDF, TXT, and DOCX files.
Chunks documents → embeds → stores in FAISS + updates BM25 corpus.
"""

import os
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from app.db.vector_store import add_documents
from app.graph.nodes.retrieval import set_bm25_corpus


CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)

# In-memory corpus for BM25 (refreshed on every ingest)
_all_chunks: List[Document] = []


def load_file(file_path: str) -> List[Document]:
    """Load a file and return raw Document objects."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(file_path, encoding="utf-8")
    elif ext == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return loader.load()


def ingest_file(file_path: str) -> int:
    """
    Full ingestion pipeline for a single file.
    Returns the number of chunks added to the vector store.
    """
    global _all_chunks

    # 1. Load
    raw_docs = load_file(file_path)

    # 2. Attach source metadata
    file_name = Path(file_path).name
    for doc in raw_docs:
        doc.metadata["source"] = file_name

    # 3. Chunk
    chunks = _splitter.split_documents(raw_docs)
    if not chunks:
        return 0

    # 4. Add to FAISS vector store (embeddings computed here)
    add_documents(chunks)

    # 5. Update BM25 corpus
    _all_chunks.extend(chunks)
    set_bm25_corpus(_all_chunks)

    print(f"[Ingest] {file_name}: {len(chunks)} chunks indexed.")
    return len(chunks)


def ingest_directory(dir_path: str) -> int:
    """Ingest all supported files in a directory."""
    total = 0
    for f in Path(dir_path).iterdir():
        if f.suffix.lower() in (".pdf", ".txt", ".md", ".docx"):
            try:
                total += ingest_file(str(f))
            except Exception as e:
                print(f"[Ingest] Error on {f.name}: {e}")
    return total
