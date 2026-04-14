"""
agents/decision_agent.py
------------------------
Decision Agent (Node 3 in LangGraph)

Responsibilities:
    - Synthesize intent, confidence, entities, and RAG context
    - Decide which action to take: answer_from_rag | call_tool | escalate | clarify
    - If a tool call is needed, construct a structured ToolCallRequest
    - Provide reasoning for observability

Decision matrix:
    ┌─────────────┬────────────────────────────────────────────────────────┐
    │ Intent      │ Decision logic                                         │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ faq         │ answer_from_rag (always)                               │
    │ refund      │ call_tool(refund_order) if order_id present            │
    │             │ clarify if order_id missing                            │
    │ booking     │ call_tool(book_service) if date+service present        │
    │             │ clarify if missing info                                │
    │ escalation  │ call_tool(escalate_to_human)                           │
    │ unknown     │ answer_from_rag if docs found, else clarify            │
    └─────────────┴────────────────────────────────────────────────────────┘

Design: Rule-based routing (fast, explainable) + LLM for ambiguous cases.
"""

import logging
from datetime import date, timedelta

from ..state import ActionType, AgentState, ToolCallRequest
from ..utils.llm_client import get_llm_client

logger = logging.getLogger(__name__)

# Confidence threshold below which we escalate or clarify
LOW_CONFIDENCE_THRESHOLD = 0.45

# System prompt for LLM-assisted decision making
DECISION_SYSTEM_PROMPT = """You are a decision-making agent for a customer support system.
Given the customer's intent, extracted entities, and retrieved knowledge base context,
decide the best action.

Return a JSON object with:
- "action": one of ["answer_from_rag", "call_tool", "escalate", "clarify"]
- "tool_name": if action is "call_tool", specify the tool name
- "tool_parameters": if action is "call_tool", specify the parameters dict
- "reasoning": brief explanation of your decision

Available tools:
- refund_order(order_id, reason): Process a refund
- book_service(service_type, preferred_date, time_slot): Schedule a service
- check_status(order_id): Check order status
- escalate_to_human(reason, priority): Create escalation ticket

Respond ONLY with valid JSON.
"""


def _rule_based_decision(
    intent: str,
    confidence: float,
    entities: dict,
    rag_context: str,
) -> tuple[ActionType, ToolCallRequest | None, str]:
    """
    Fast rule-based decision engine.

    Returns:
        (action, tool_call_request_or_None, reasoning)
    """

    # ── Low confidence → ask for clarification ────────────────────────────
    if confidence < LOW_CONFIDENCE_THRESHOLD and intent == "unknown":
        return (
            "clarify",
            None,
            f"Intent unclear (confidence={confidence:.2f}). Asking user to clarify.",
        )

    # ── FAQ: always use RAG ────────────────────────────────────────────────
    if intent == "faq":
        return (
            "answer_from_rag",
            None,
            "FAQ intent detected. Answering from knowledge base.",
        )

    # ── Escalation: always escalate ───────────────────────────────────────
    if intent == "escalation":
        return (
            "call_tool",
            ToolCallRequest(
                tool_name="escalate_to_human",
                parameters={
                    "reason": "Customer requested escalation or expressed serious dissatisfaction",
                    "priority": "high",
                },
                reason="Escalation intent detected",
            ),
            "Escalation intent. Creating a ticket for the senior support team.",
        )

    # ── Refund: need order_id ─────────────────────────────────────────────
    if intent == "refund":
        order_id = entities.get("order_id")
        if order_id:
            return (
                "call_tool",
                ToolCallRequest(
                    tool_name="refund_order",
                    parameters={
                        "order_id": order_id,
                        "reason": entities.get("reason", "Customer request"),
                    },
                    reason=f"Refund requested for order {order_id}",
                ),
                f"Refund intent with order_id={order_id}. Calling refund API.",
            )
        else:
            return (
                "clarify",
                None,
                "Refund intent but no order_id found. Must ask customer for it.",
            )

    # ── Booking: need service_type and date ───────────────────────────────
    if intent == "booking":
        service_type = entities.get("service_type")
        date_str = entities.get("date")

        if service_type and date_str:
            # Try to normalize date to YYYY-MM-DD
            normalized_date = _normalize_date(date_str)
            return (
                "call_tool",
                ToolCallRequest(
                    tool_name="book_service",
                    parameters={
                        "service_type": service_type,
                        "preferred_date": normalized_date or date_str,
                        "time_slot": entities.get("time_slot", "morning"),
                    },
                    reason=f"Booking {service_type} on {date_str}",
                ),
                f"Booking intent with service={service_type}, date={date_str}.",
            )

        elif service_type and not date_str:
            return "clarify", None, f"Booking '{service_type}' but no date provided."
        elif not service_type and date_str:
            return "clarify", None, f"Date provided but service type unclear."
        else:
            return "clarify", None, "Need both service type and date to book."

    # ── Unknown with good RAG context → try answering ─────────────────────
    if intent == "unknown":
        has_docs = rag_context and "No relevant context" not in rag_context
        if has_docs:
            return (
                "answer_from_rag",
                None,
                "Unknown intent but RAG found relevant context. Attempting answer.",
            )
        return (
            "clarify",
            None,
            "Unknown intent and no relevant context found.",
        )

    # ── Default fallback ──────────────────────────────────────────────────
    return (
        "answer_from_rag",
        None,
        f"No specific rule matched for intent '{intent}'. Defaulting to RAG answer.",
    )


def _normalize_date(date_str: str) -> str | None:
    """
    Attempt to normalize various date formats to YYYY-MM-DD.
    Returns None if normalization fails (let the tool handle it).
    """
    from datetime import datetime

    formats = ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%B %d", "%B %d, %Y"]
    for fmt in formats:
        try:
            parsed = datetime.strptime(date_str, fmt)
            # If year is missing, assume current or next year
            if parsed.year == 1900:
                today = date.today()
                parsed = parsed.replace(year=today.year)
                if parsed.date() < today:
                    parsed = parsed.replace(year=today.year + 1)
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


# ── Main Agent Function ────────────────────────────────────────────────────────
def decision_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Decision Agent.

    Reads:  state["intent"], state["intent_confidence"],
            state["extracted_entities"], state["rag_context"]
    Writes: state["action"], state["tool_call_request"], state["decision_reasoning"]

    Args:
        state: Shared AgentState

    Returns:
        Updated AgentState with decision fields
    """
    intent = state.get("intent", "unknown")
    confidence = state.get("intent_confidence", 0.0)
    entities = state.get("extracted_entities", {})
    rag_context = state.get("rag_context", "")

    logger.info(f"[DecisionAgent] Making decision for intent='{intent}' conf={confidence:.2f}")

    # ── Primary: rule-based decision (fast, explainable) ──────────────────
    action, tool_request, reasoning = _rule_based_decision(
        intent, confidence, entities, rag_context
    )

    logger.info(f"[DecisionAgent] Decision: {action} | Reason: {reasoning}")

    # ── Check if we need status check (common case missed by basic rules) ──
    # User mentions order status with an order ID
    if (
        action == "answer_from_rag"
        and intent == "faq"
        and entities.get("order_id")
        and any(kw in state.get("user_message", "").lower() for kw in ["status", "where", "track", "delivered"])
    ):
        logger.info("[DecisionAgent] Override: FAQ with order_id + status keywords → check_status tool")
        action = "call_tool"
        tool_request = ToolCallRequest(
            tool_name="check_status",
            parameters={"order_id": entities["order_id"]},
            reason="User asking for order status with valid order ID",
        )
        reasoning = f"Order status check for {entities['order_id']}"

    return {
        **state,
        "action": action,
        "tool_call_request": tool_request,
        "decision_reasoning": reasoning,
    }
