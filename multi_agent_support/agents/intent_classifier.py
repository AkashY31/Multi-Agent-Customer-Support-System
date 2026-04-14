"""
agents/intent_classifier.py
----------------------------
Intent Classifier Agent (Node 1 in LangGraph)

Responsibilities:
    - Classify user message into: faq | refund | booking | escalation | unknown
    - Extract structured entities (order_id, dates, service types)
    - Return confidence score for routing decisions

Design: Uses Ollama with a structured JSON prompt. Falls back to
keyword-matching heuristics if the LLM call fails.
"""

import logging
import re
from typing import Any

from ..state import AgentState, IntentType
from ..utils.llm_client import get_llm_client

logger = logging.getLogger(__name__)

# ── System prompt for intent classification ────────────────────────────────────
INTENT_SYSTEM_PROMPT = """You are an intent classification system for a customer support chatbot.

Analyze the user's message and return a JSON object with:
- "intent": one of ["faq", "refund", "booking", "escalation", "unknown"]
- "confidence": float between 0.0 and 1.0
- "entities": dict of extracted entities

Intent definitions:
- faq: General questions about products, policies, shipping, payments, account
- refund: Requests for money back, order cancellations, returns, chargeback
- booking: Scheduling service appointments, installations, consultations, maintenance
- escalation: Angry customers, legal threats, complaints about previous bad service, requests for manager
- unknown: Cannot determine intent or completely off-topic

Entity extraction guidelines:
- order_id: Match patterns like ORD-XXXXX or order numbers
- date: Any date mentioned (normalize to YYYY-MM-DD if possible)
- service_type: installation, maintenance, consultation
- amount: Any monetary amount mentioned
- product_name: Product or service name mentioned

Respond ONLY with valid JSON. No explanation, no markdown.

Example output:
{"intent": "refund", "confidence": 0.92, "entities": {"order_id": "ORD-12345", "reason": "item damaged"}}
"""


def _keyword_fallback(message: str) -> tuple[IntentType, float]:
    """
    Keyword-based intent detection as a fallback when LLM is unavailable.

    Returns:
        (intent, confidence) tuple
    """
    message_lower = message.lower()

    refund_keywords = {"refund", "return", "money back", "cancel", "chargeback", "reimburse"}
    booking_keywords = {"book", "schedule", "appointment", "install", "maintenance", "consultation", "service"}
    escalation_keywords = {"manager", "supervisor", "complaint", "lawsuit", "legal", "unacceptable", "terrible"}
    faq_keywords = {"how", "what", "when", "where", "why", "help", "policy", "shipping", "payment", "price"}

    scores = {
        "refund": sum(1 for k in refund_keywords if k in message_lower),
        "booking": sum(1 for k in booking_keywords if k in message_lower),
        "escalation": sum(1 for k in escalation_keywords if k in message_lower),
        "faq": sum(1 for k in faq_keywords if k in message_lower),
    }

    best_intent = max(scores, key=scores.get)
    best_score = scores[best_intent]

    if best_score == 0:
        return "unknown", 0.3

    # Normalize confidence: more keyword hits = higher confidence, capped
    confidence = min(0.5 + best_score * 0.1, 0.75)
    return best_intent, confidence


def _extract_entities_regex(message: str) -> dict[str, Any]:
    """Extract common entities with regex (backup for entity extraction)."""
    entities: dict[str, Any] = {}

    # Order ID: ORD- followed by alphanumeric
    order_match = re.search(r"\bORD-\w+\b", message, re.IGNORECASE)
    if order_match:
        entities["order_id"] = order_match.group().upper()

    # Date patterns (basic)
    date_match = re.search(
        r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2})\b",
        message,
        re.IGNORECASE,
    )
    if date_match:
        entities["date"] = date_match.group()

    # Monetary amounts
    amount_match = re.search(r"\$[\d,]+(?:\.\d{2})?", message)
    if amount_match:
        entities["amount"] = amount_match.group()

    # Service type
    for service in ["installation", "maintenance", "consultation"]:
        if service in message.lower():
            entities["service_type"] = service
            break

    return entities


# ── Main Agent Function ────────────────────────────────────────────────────────
def intent_classifier_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Intent Classifier Agent.

    Reads:  state["user_message"], state["conversation_history"]
    Writes: state["intent"], state["intent_confidence"], state["extracted_entities"]

    Args:
        state: Shared AgentState from LangGraph

    Returns:
        Updated AgentState with intent fields populated
    """
    user_message = state.get("user_message", "")
    history = state.get("conversation_history", [])

    logger.info(f"[IntentClassifier] Classifying: '{user_message[:80]}...'")

    if not user_message.strip():
        logger.warning("[IntentClassifier] Empty message received")
        return {
            **state,
            "intent": "unknown",
            "intent_confidence": 0.0,
            "extracted_entities": {},
        }

    # ── Build context-aware prompt ─────────────────────────────────────────
    # Include last 2 turns for context (intent may be clarification of prior turn)
    context_str = ""
    if history:
        recent = history[-4:] if len(history) >= 4 else history
        context_str = "\n".join(
            f"{t['role'].title()}: {t['content']}" for t in recent
        )
        context_str = f"\nPrior conversation:\n{context_str}\n\n"

    prompt = (
        f"{context_str}"
        f"Classify the intent of this customer message:\n"
        f"Customer: {user_message}"
    )

    # ── LLM call ──────────────────────────────────────────────────────────
    try:
        llm = get_llm_client()
        result = llm.generate_json(
            prompt=prompt,
            system_prompt=INTENT_SYSTEM_PROMPT,
            fallback={"intent": "unknown", "confidence": 0.3, "entities": {}},
        )

        intent = result.get("intent", "unknown")
        confidence = float(result.get("confidence", 0.3))
        entities = result.get("entities", {})

        # Validate intent is a known type
        valid_intents = {"faq", "refund", "booking", "escalation", "unknown"}
        if intent not in valid_intents:
            logger.warning(f"[IntentClassifier] Unknown intent from LLM: '{intent}', defaulting to 'unknown'")
            intent = "unknown"
            confidence = 0.3

        logger.info(f"[IntentClassifier] Intent: {intent} (confidence: {confidence:.2f}), entities: {entities}")

    except Exception as e:
        logger.warning(f"[IntentClassifier] LLM failed, using keyword fallback: {e}")
        intent, confidence = _keyword_fallback(user_message)
        entities = _extract_entities_regex(user_message)

    # ── Regex entity extraction augments LLM entities ─────────────────────
    regex_entities = _extract_entities_regex(user_message)
    merged_entities = {**regex_entities, **entities}  # LLM takes precedence

    return {
        **state,
        "intent": intent,
        "intent_confidence": confidence,
        "extracted_entities": merged_entities,
    }
