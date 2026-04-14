"""
agents/retriever.py
-------------------
RAG Retriever Agent (Node 2 in LangGraph)

Responsibilities:
    - Take the user message + detected intent as search signal
    - Query FAISS knowledge base for top-k relevant documents
    - Format retrieved chunks into a context string for the LLM
    - Attach retrieval metadata for observability

Design:
    - Hybrid query: combines user message with intent label for better retrieval
    - Relevance threshold: low-scoring docs are filtered out
    - Context is ranked and truncated to stay within LLM context window
"""

import logging

from ..rag.knowledge_base import KnowledgeBase, get_knowledge_base
from ..state import AgentState, RetrievedDocument

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────
TOP_K = 4                  # Number of docs to retrieve
RELEVANCE_THRESHOLD = 0.2  # Min cosine similarity to include a doc
MAX_CONTEXT_CHARS = 3000   # Max total context length passed to LLM

# Module-level KB singleton (loaded once at first use)
_kb: KnowledgeBase | None = None


def _get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = get_knowledge_base()
    return _kb


def _build_hybrid_query(user_message: str, intent: str) -> str:
    """
    Create a hybrid search query combining message content and intent.

    Prepending intent keywords improves retrieval precision for
    queries that are phrased indirectly (e.g., "I'm not happy with my order"
    retrieves better refund docs when prefixed with "refund").
    """
    intent_hints = {
        "refund": "refund return money back cancellation",
        "booking": "book appointment schedule service installation",
        "faq": "help information policy how",
        "escalation": "complaint escalate manager senior support",
        "unknown": "",
    }
    prefix = intent_hints.get(intent, "")
    return f"{prefix} {user_message}".strip()


def _format_context(docs: list[dict]) -> str:
    """
    Format retrieved documents into a numbered context string.

    Format:
        [1] (source: policy/refund, relevance: 0.87)
        Refunds are processed within 5-7 business days...

        [2] (source: policy/refund-exclusions, relevance: 0.71)
        Digital products are non-refundable...
    """
    if not docs:
        return "No relevant context found."

    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("source", "unknown")
        score = doc.get("relevance_score", 0.0)
        content = doc["content"].strip()
        parts.append(f"[{i}] (source: {source}, relevance: {score:.2f})\n{content}")

    context = "\n\n".join(parts)

    # Truncate to token budget (rough char estimate)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n... [context truncated]"

    return context


# ── Main Agent Function ────────────────────────────────────────────────────────
def retriever_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: RAG Retriever Agent.

    Reads:  state["user_message"], state["intent"]
    Writes: state["retrieved_docs"], state["rag_context"]

    Args:
        state: Shared AgentState

    Returns:
        Updated AgentState with retrieval results
    """
    user_message = state.get("user_message", "")
    intent = state.get("intent", "unknown")

    logger.info(f"[Retriever] Running RAG search for intent='{intent}'")

    if not user_message.strip():
        return {
            **state,
            "retrieved_docs": [],
            "rag_context": "No relevant context found.",
        }

    # ── Build search query ─────────────────────────────────────────────────
    query = _build_hybrid_query(user_message, intent)
    logger.debug(f"[Retriever] Search query: '{query[:100]}'")

    # ── Execute vector search ──────────────────────────────────────────────
    try:
        kb = _get_kb()
        raw_results = kb.search(query, top_k=TOP_K)
    except Exception as e:
        logger.error(f"[Retriever] FAISS search failed: {e}")
        return {
            **state,
            "retrieved_docs": [],
            "rag_context": "Knowledge base unavailable. Proceeding without retrieved context.",
            "error": f"RAG retrieval failed: {e}",
        }

    # ── Filter by relevance threshold ──────────────────────────────────────
    filtered_docs = [
        doc for doc in raw_results
        if doc.get("relevance_score", 0.0) >= RELEVANCE_THRESHOLD
    ]

    if len(filtered_docs) < len(raw_results):
        logger.debug(
            f"[Retriever] Filtered {len(raw_results) - len(filtered_docs)} "
            f"low-relevance docs (threshold={RELEVANCE_THRESHOLD})"
        )

    # ── Prioritize docs matching the detected intent ───────────────────────
    # Intent-matching docs float to the top
    docs_sorted = sorted(
        filtered_docs,
        key=lambda d: (
            1 if d.get("category") == intent else 0,   # Intent match first
            d.get("relevance_score", 0.0),               # Then by score
        ),
        reverse=True,
    )

    # ── Format for LLM context injection ──────────────────────────────────
    rag_context = _format_context(docs_sorted)

    # Convert to typed RetrievedDocument list for state
    typed_docs: list[RetrievedDocument] = [
        RetrievedDocument(
            content=doc["content"],
            source=doc.get("source", "unknown"),
            relevance_score=doc.get("relevance_score", 0.0),
        )
        for doc in docs_sorted
    ]

    logger.info(
        f"[Retriever] Retrieved {len(typed_docs)} docs "
        f"(scores: {[round(d['relevance_score'], 2) for d in docs_sorted]})"
    )

    return {
        **state,
        "retrieved_docs": typed_docs,
        "rag_context": rag_context,
    }
