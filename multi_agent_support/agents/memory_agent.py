"""
agents/memory_agent.py
----------------------
Memory Agent — two roles in the LangGraph pipeline:

    1. memory_load_agent  (Node 0 — FIRST node)
       - Called at the START of each conversation turn
       - Loads conversation history from persistent store
       - Injects history into AgentState for context

    2. memory_save_agent  (Node 6 — LAST node)
       - Called at the END of each conversation turn
       - Persists the new user message and assistant response
       - Keeps the SQLite store up to date

Using two separate functions (not one) keeps the LangGraph node
responsibilities clean and avoids load/save race conditions.
"""

import logging
import uuid

from ..memory.memory_store import get_memory
from ..state import AgentState

logger = logging.getLogger(__name__)

# Number of history turns to inject into state (sliding window)
HISTORY_WINDOW = 10


def memory_load_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Memory Load (first node in graph).

    - Assigns a session_id if not already set
    - Loads last HISTORY_WINDOW turns from the memory store
    - Injects into state["conversation_history"]

    Reads:  state["session_id"] (optional)
    Writes: state["session_id"], state["conversation_history"]
    """
    session_id = state.get("session_id")

    # Generate a session ID for new sessions
    if not session_id:
        session_id = str(uuid.uuid4())
        logger.info(f"[MemoryLoad] New session: {session_id}")
    else:
        logger.info(f"[MemoryLoad] Continuing session: {session_id}")

    # Load conversation history
    try:
        memory = get_memory()
        history = memory.get_history(session_id, last_n=HISTORY_WINDOW)
        logger.debug(f"[MemoryLoad] Loaded {len(history)} turns for session {session_id}")
    except Exception as e:
        logger.error(f"[MemoryLoad] Failed to load history: {e}")
        history = []

    return {
        **state,
        "session_id": session_id,
        "conversation_history": history,
    }


def memory_save_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Memory Save (last node in graph).

    - Persists user message and final assistant response
    - Does NOT modify any other state fields

    Reads:  state["session_id"], state["user_message"], state["final_response"]
    Writes: (nothing — side effect only: writes to DB)
    """
    session_id = state.get("session_id", "")
    user_message = state.get("user_message", "")
    final_response = state.get("final_response", "")

    if not session_id:
        logger.warning("[MemorySave] No session_id found, skipping memory save")
        return state

    try:
        memory = get_memory()

        if user_message:
            memory.add_turn(session_id, "user", user_message)

        if final_response:
            memory.add_turn(session_id, "assistant", final_response)

        logger.debug(f"[MemorySave] Persisted turn for session {session_id}")

    except Exception as e:
        logger.error(f"[MemorySave] Failed to save conversation: {e}")
        # Never crash the pipeline on a memory save failure

    return state
