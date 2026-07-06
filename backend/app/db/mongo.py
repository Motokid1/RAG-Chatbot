"""
db/mongo.py
-----------
Async MongoDB client using Motor.
Collections:
  - sessions : { _id (str uuid), name (str), created_at, updated_at }
  - messages : { session_id, role, content, sources, timestamp }
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import List, Optional

import motor.motor_asyncio
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "rag_chatbot")

_client: Optional[motor.motor_asyncio.AsyncIOMotorClient] = None


def get_client() -> motor.motor_asyncio.AsyncIOMotorClient:
    global _client
    if _client is None:
        _client = motor.motor_asyncio.AsyncIOMotorClient(MONGODB_URI)
    return _client


def get_db():
    return get_client()[MONGODB_DB]


# ── Sessions ─────────────────────────────────────────────────────────────────

async def create_session(name: str = "New chat") -> dict:
    db = get_db()
    session = {
        "_id": str(uuid.uuid4()),
        "name": name,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    await db.sessions.insert_one(session)
    return session


async def get_all_sessions() -> List[dict]:
    db = get_db()
    cursor = db.sessions.find({}).sort("updated_at", -1)
    return await cursor.to_list(length=100)


async def get_session(session_id: str) -> Optional[dict]:
    db = get_db()
    return await db.sessions.find_one({"_id": session_id})


async def rename_session(session_id: str, name: str) -> None:
    db = get_db()
    await db.sessions.update_one(
        {"_id": session_id},
        {"$set": {"name": name, "updated_at": datetime.now(timezone.utc)}},
    )


async def delete_session(session_id: str) -> None:
    db = get_db()
    await db.sessions.delete_one({"_id": session_id})
    await db.messages.delete_many({"session_id": session_id})


# ── Messages ─────────────────────────────────────────────────────────────────

async def add_message(
    session_id: str,
    role: str,
    content: str,
    sources: Optional[List[str]] = None,
) -> None:
    db = get_db()
    await db.messages.insert_one(
        {
            "session_id": session_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "timestamp": datetime.now(timezone.utc),
        }
    )
    # Bump session's updated_at so the sidebar sorts correctly
    await db.sessions.update_one(
        {"_id": session_id},
        {"$set": {"updated_at": datetime.now(timezone.utc)}},
    )


async def get_messages(session_id: str, limit: int = 20) -> List[dict]:
    db = get_db()
    cursor = db.messages.find({"session_id": session_id}).sort("timestamp", 1)
    msgs = await cursor.to_list(length=limit)
    return [{"role": m["role"], "content": m["content"], "sources": m.get("sources", [])} for m in msgs]
