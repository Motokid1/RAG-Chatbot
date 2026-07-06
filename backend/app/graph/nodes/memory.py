"""
graph/nodes/memory.py
---------------------
LangGraph nodes for persistent memory via MongoDB.

CONCEPT: Each node receives the full GraphState and returns a dict
of only the keys it wants to update. LangGraph merges the changes.
"""

from app.db.mongo import add_message, get_messages
from app.graph.state import GraphState


async def load_memory(state: GraphState) -> dict:
    """
    Node 1: Load the last 10 turns from MongoDB for this session.
    Populates state["chat_history"] so later nodes can use it.
    """
    history = await get_messages(state["session_id"], limit=20)
    return {"chat_history": history}


async def save_memory(state: GraphState) -> dict:
    """
    Node 9 (final): Persist the assistant's answer to MongoDB.
    Also saves the user query turn if it isn't stored yet.
    """
    await add_message(
        session_id=state["session_id"],
        role="assistant",
        content=state["answer"],
        sources=state.get("sources", []),
    )
    return {}
