"""
memory/memory_store.py
----------------------
Conversation memory backend using SQLite for persistence.

Supports:
    - Multi-session conversation history
    - Sliding window context (last N turns)
    - Full history retrieval for summarization
    - Clean session management

In production: swap SQLite for Redis, PostgreSQL, or a vector store
like ChromaDB for semantic memory retrieval.
"""

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator, Optional

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "conversations.db")


class ConversationMemory:
    """
    SQLite-backed conversation memory store.

    Schema:
        conversations(session_id, role, content, timestamp)

    Usage:
        mem = ConversationMemory()
        mem.add_turn("session-123", "user", "I need a refund")
        mem.add_turn("session-123", "assistant", "Sure! Please provide your order ID.")
        history = mem.get_history("session-123", last_n=6)
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        # For :memory: DBs keep one persistent connection (each new connect() is a fresh DB)
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if db_path == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
        self._init_db()

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for safe SQLite connections."""
        if self._persistent_conn is not None:
            try:
                yield self._persistent_conn
                self._persistent_conn.commit()
            except Exception:
                self._persistent_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        """Create the conversations table if it doesn't exist."""
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT    NOT NULL,
                    role       TEXT    NOT NULL CHECK(role IN ('user', 'assistant')),
                    content    TEXT    NOT NULL,
                    timestamp  TEXT    NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session ON conversations(session_id, id)"
            )
        logger.debug(f"Memory DB initialized at {self.db_path}")

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """
        Persist a single conversation turn.

        Args:
            session_id: Unique session identifier
            role: "user" or "assistant"
            content: Message text
        """
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?,?,?,?)",
                (session_id, role, content, timestamp),
            )
        logger.debug(f"[{session_id}] Stored {role} turn ({len(content)} chars)")

    def get_history(
        self, session_id: str, last_n: Optional[int] = 10
    ) -> list[dict]:
        """
        Retrieve conversation history for a session.

        Args:
            session_id: Session to retrieve
            last_n: If set, return only the last N turns (sliding window)

        Returns:
            List of {"role": ..., "content": ..., "timestamp": ...}
        """
        query = "SELECT role, content, timestamp FROM conversations WHERE session_id=? ORDER BY id"
        with self._conn() as conn:
            rows = conn.execute(query, (session_id,)).fetchall()

        history = [dict(r) for r in rows]

        if last_n is not None:
            history = history[-last_n:]

        return history

    def clear_session(self, session_id: str) -> None:
        """Delete all turns for a session (useful for testing)."""
        with self._conn() as conn:
            conn.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
        logger.info(f"Cleared session: {session_id}")

    def format_for_llm(self, history: list[dict]) -> str:
        """
        Format history as a text block for injection into LLM prompts.

        Returns something like:
            User: Hello
            Assistant: Hi! How can I help you?
        """
        if not history:
            return "(No prior conversation)"

        lines = []
        for turn in history:
            role_label = "User" if turn["role"] == "user" else "Assistant"
            lines.append(f"{role_label}: {turn['content']}")
        return "\n".join(lines)


# ── Singleton accessor ────────────────────────────────────────────────────────
_memory: Optional[ConversationMemory] = None


def get_memory() -> ConversationMemory:
    """Return or create the module-level memory store singleton."""
    global _memory
    if _memory is None:
        _memory = ConversationMemory()
    return _memory
