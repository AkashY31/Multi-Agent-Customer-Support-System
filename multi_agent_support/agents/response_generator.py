"""
agents/response_generator.py
-----------------------------
Response Generator Agent (Node 5 in LangGraph)

Responsibilities:
    - Synthesize everything collected so far into a final human response
    - Handle all action types: answer_from_rag | call_tool (success/fail) | clarify | escalate
    - Maintain a warm, professional, consistent tone
    - Include relevant tool result details naturally in the response

Design: Each action type has a purpose-built prompt template. The LLM
reads the RAG context, tool result, and conversation history and writes
a grounded, natural response. Falls back to template strings if LLM fails.
"""

import json
import logging

from ..state import AgentState
from ..utils.llm_client import get_llm_client

logger = logging.getLogger(__name__)

# ── System prompt (shared across all response types) ──────────────────────────
RESPONSE_SYSTEM_PROMPT = """You are a helpful, professional, and empathetic customer support agent.

Guidelines:
- Be concise but thorough — don't pad with filler phrases
- Use the provided context/data — don't invent information
- If a tool was used, naturally incorporate the result into your response
- Maintain a warm, human tone — you're not a robot
- Use bullet points or numbered lists only when it genuinely helps readability
- Never say "Based on my training" or "As an AI"
- If you need to ask for information, ask for ONE specific thing at a time
- Sign off naturally — don't over-thank the customer

Output ONLY the response text the customer should see. No internal reasoning.
"""

# ── Action-specific prompt templates ──────────────────────────────────────────

def _build_rag_answer_prompt(state: AgentState) -> str:
    return f"""The customer asked:
"{state.get('user_message', '')}"

Relevant knowledge base context:
{state.get('rag_context', 'No context available.')}

Conversation history (for context):
{_format_history(state.get('conversation_history', []))}

Write a helpful response to the customer's question using the context above.
If the context doesn't fully answer the question, say what you do know and offer to help further."""


def _build_tool_success_prompt(state: AgentState) -> str:
    tool_result = state.get("tool_call_result", {})
    tool_name = tool_result.get("tool_name", "")
    result_data = tool_result.get("result", {})

    return f"""The customer asked:
"{state.get('user_message', '')}"

The system performed action: {tool_name}
Result: {json.dumps(result_data, indent=2)}

Knowledge base context (for additional info):
{state.get('rag_context', '')}

Write a clear, friendly response that:
1. Confirms the action was completed
2. Includes the relevant details from the result (e.g., confirmation codes, dates, IDs)
3. Sets appropriate expectations (e.g., processing times)
4. Offers next steps if relevant"""


def _build_tool_failure_prompt(state: AgentState) -> str:
    tool_result = state.get("tool_call_result", {})
    tool_name = tool_result.get("tool_name", "")
    error = tool_result.get("error", "An error occurred")
    partial_result = tool_result.get("result", {})

    return f"""The customer asked:
"{state.get('user_message', '')}"

The system attempted: {tool_name}
Error encountered: {error}
Partial result (if any): {json.dumps(partial_result)}

Write an empathetic response that:
1. Acknowledges the issue without blaming the customer
2. Explains what happened in plain language (no technical jargon)
3. Proposes a clear next step or alternative
4. If there's a suggested alternative in the partial result, mention it"""


def _build_clarify_prompt(state: AgentState) -> str:
    intent = state.get("intent", "unknown")
    entities = state.get("extracted_entities", {})
    decision_reason = state.get("decision_reasoning", "")

    # Determine what's missing
    missing_info_map = {
        "refund": "your order ID (format: ORD-XXXXX)",
        "booking": "the service type (installation, maintenance, or consultation) and your preferred date",
        "unknown": "a bit more detail about how I can help you",
    }
    missing = missing_info_map.get(intent, "a few more details")

    return f"""The customer said:
"{state.get('user_message', '')}"

Context: {decision_reason}
Already provided: {json.dumps(entities) if entities else 'Nothing yet'}

Write a polite, specific clarification request asking for: {missing}
Keep it brief — one clear question. Don't list all the things they need to provide."""


def _build_escalation_success_prompt(state: AgentState) -> str:
    tool_result = state.get("tool_call_result", {})
    result_data = tool_result.get("result", {})

    return f"""The customer's issue is being escalated to a senior support agent.

Escalation ticket details:
{json.dumps(result_data, indent=2)}

Write a reassuring response that:
1. Acknowledges their concern with empathy
2. Confirms the escalation was created (include ticket ID if present)
3. Sets clear expectations on response time
4. Does not over-promise or make guarantees"""


def _format_history(history: list[dict]) -> str:
    """Format last 4 turns of history as readable text."""
    if not history:
        return "(No prior conversation)"
    recent = history[-4:] if len(history) >= 4 else history
    return "\n".join(
        f"{'Customer' if t['role'] == 'user' else 'Agent'}: {t['content']}"
        for t in recent
    )


# ── Fallback template responses (no LLM) ─────────────────────────────────────
def _fallback_response(state: AgentState) -> str:
    """Return a template response if LLM is unavailable."""
    action = state.get("action", "clarify")
    tool_result = state.get("tool_call_result")

    if action == "call_tool" and tool_result:
        if tool_result.get("success"):
            tool_name = tool_result.get("tool_name", "action")
            result = tool_result.get("result", {})
            if tool_name == "refund_order":
                return (
                    f"Your refund has been initiated! Refund ID: {result.get('refund_id', 'N/A')}. "
                    f"Expected arrival: {result.get('estimated_arrival', '5-7 business days')}."
                )
            elif tool_name == "book_service":
                return (
                    f"Your {result.get('service_type', 'service')} appointment is confirmed! "
                    f"Confirmation: {result.get('confirmation_code', 'N/A')} on "
                    f"{result.get('date', 'your selected date')} ({result.get('time_window', '')})."
                )
            elif tool_name == "check_status":
                return (
                    f"Order {result.get('order_id', '')}: {result.get('message', 'Status retrieved.')} "
                    f"{result.get('eta', '')}"
                )
            elif tool_name == "escalate_to_human":
                return (
                    f"I've escalated your case to our senior support team. "
                    f"Ticket ID: {result.get('ticket_id', 'N/A')}. "
                    f"Expected response time: {result.get('estimated_response', '4-8 hours')}."
                )
        else:
            return (
                f"I encountered an issue: {tool_result.get('error', 'Unknown error')}. "
                "Please contact support at 1-800-555-0100 for immediate assistance."
            )

    if action == "clarify":
        intent = state.get("intent", "unknown")
        if intent == "refund":
            return "I'd be happy to help with your refund. Could you please provide your order ID? (Format: ORD-XXXXX)"
        elif intent == "booking":
            return "I'd love to schedule a service for you. What type of service do you need, and what date works best?"
        return "Could you provide a bit more detail about how I can help you today?"

    # Default: present RAG context in a readable way
    rag = state.get("rag_context", "")
    if rag and "No relevant" not in rag:
        # Extract just the content lines from the numbered context
        lines = [l for l in rag.split("\n") if not l.startswith("[") and l.strip()]
        return " ".join(lines[:3]) if lines else "I'm here to help! Could you tell me more about your issue?"

    return "I'm here to help! Could you tell me more about your issue?"


# ── Main Agent Function ────────────────────────────────────────────────────────
def response_generator_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Response Generator Agent.

    Reads:  state["action"], state["tool_call_result"], state["rag_context"],
            state["conversation_history"], state["user_message"]
    Writes: state["final_response"]

    Args:
        state: Shared AgentState

    Returns:
        Updated AgentState with final_response
    """
    action = state.get("action", "clarify")
    tool_result = state.get("tool_call_result")

    logger.info(f"[ResponseGenerator] Generating response for action='{action}'")

    # ── Select prompt template based on action + tool result ──────────────
    if action == "call_tool" and tool_result:
        if tool_result.get("tool_name") == "escalate_to_human":
            prompt = _build_escalation_success_prompt(state)
        elif tool_result.get("success"):
            prompt = _build_tool_success_prompt(state)
        else:
            prompt = _build_tool_failure_prompt(state)

    elif action == "answer_from_rag":
        prompt = _build_rag_answer_prompt(state)

    elif action == "clarify":
        prompt = _build_clarify_prompt(state)

    else:
        # Fallback for unexpected action values
        prompt = _build_rag_answer_prompt(state)

    # ── Generate response via Ollama ───────────────────────────────────────
    try:
        llm = get_llm_client()
        final_response = llm.generate(
            prompt=prompt,
            system_prompt=RESPONSE_SYSTEM_PROMPT,
            temperature=0.4,  # Some creativity but grounded
        )
        logger.info(f"[ResponseGenerator] Generated {len(final_response)} chars")

    except Exception as e:
        logger.error(f"[ResponseGenerator] LLM failed, using fallback: {e}")
        final_response = _fallback_response(state)

    # ── Sanity check: ensure we always return something ───────────────────
    if not final_response or len(final_response.strip()) < 5:
        final_response = _fallback_response(state)

    return {
        **state,
        "final_response": final_response.strip(),
    }
