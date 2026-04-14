"""
state.py
--------
Central AgentState definition shared across ALL agents in the LangGraph pipeline.

Design principle: State is the "message bus" in A2A communication.
Each agent reads what it needs, writes its outputs, and passes the
enriched state to the next node. No agent holds private state.
"""

from typing import Any, Literal, Optional
from typing_extensions import TypedDict


# ── Intent types ──────────────────────────────────────────────────────────────
IntentType = Literal["faq", "refund", "booking", "escalation", "unknown"]

# ── Action types (decided by Decision Agent) ──────────────────────────────────
ActionType = Literal[
    "answer_from_rag",   # Use retrieved context directly
    "call_tool",         # Invoke a simulated API tool
    "escalate",          # Hand off to human agent
    "clarify",           # Ask user for more info
]


class ToolCallRequest(TypedDict):
    """Structured tool invocation request from Decision Agent → Tool Agent."""
    tool_name: str              # e.g. "refund_order", "book_service", "check_status"
    parameters: dict[str, Any]  # Tool-specific parameters
    reason: str                 # Why this tool was chosen


class ToolCallResult(TypedDict):
    """Result returned by Tool Agent after execution."""
    tool_name: str
    success: bool
    result: dict[str, Any]      # Structured result payload
    error: Optional[str]        # Error message if failed


class RetrievedDocument(TypedDict):
    """A single document chunk returned by the RAG Retriever Agent."""
    content: str
    source: str
    relevance_score: float


class ConversationTurn(TypedDict):
    """A single turn in the conversation history."""
    role: Literal["user", "assistant"]
    content: str
    timestamp: str


# ── THE MASTER STATE ──────────────────────────────────────────────────────────
class AgentState(TypedDict, total=False):
    """
    Shared state object that flows through every node in the LangGraph graph.

    Fields are progressively populated as the state traverses agents:
      1. Memory Agent       → loads `conversation_history`, `session_id`
      2. Intent Classifier  → writes `intent`, `intent_confidence`
      3. RAG Retriever      → writes `retrieved_docs`, `rag_context`
      4. Decision Agent     → writes `action`, `tool_call_request`
      5. Tool Agent         → writes `tool_call_result`
      6. Response Generator → writes `final_response`
      7. Memory Agent       → persists updated history (end of graph)

    Using `total=False` so every field is optional — agents only
    write what they're responsible for, preventing attribute errors.
    """

    # ── Input ──────────────────────────────────────────────────────────────
    user_message: str           # Raw user input
    session_id: str             # Unique session identifier for memory lookup

    # ── Memory (loaded at start, persisted at end) ─────────────────────────
    conversation_history: list[ConversationTurn]

    # ── Intent Classifier output ───────────────────────────────────────────
    intent: IntentType
    intent_confidence: float    # 0.0–1.0
    extracted_entities: dict[str, Any]  # e.g. {"order_id": "ORD-123", "date": "2025-07-01"}

    # ── RAG Retriever output ───────────────────────────────────────────────
    retrieved_docs: list[RetrievedDocument]
    rag_context: str            # Concatenated, ranked context string for the LLM

    # ── Decision Agent output ──────────────────────────────────────────────
    action: ActionType
    tool_call_request: Optional[ToolCallRequest]
    decision_reasoning: str     # For observability / debugging

    # ── Tool Agent output ─────────────────────────────────────────────────
    tool_call_result: Optional[ToolCallResult]

    # ── Response Generator output ─────────────────────────────────────────
    final_response: str

    # ── Error handling ────────────────────────────────────────────────────
    error: Optional[str]        # Set by any agent that encounters a fatal error
    fallback_triggered: bool    # True if a fallback path was taken
