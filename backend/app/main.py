"""
main.py
-------
FastAPI application entrypoint.
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.db.mongo import get_db

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: verify MongoDB connection."""
    db = get_db()
    await db.command("ping")
    print("[Startup] MongoDB connected.")

    # Create indexes for fast lookups
    await db.messages.create_index("session_id")
    await db.sessions.create_index([("updated_at", -1)])
    print("[Startup] Indexes ensured.")
    yield
    print("[Shutdown] Clean exit.")


app = FastAPI(
    title="LangGraph RAG Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok"}
