"""
graph.py
--------
LangGraph State Machine — The Orchestration Layer

This file defines the complete multi-agent graph:
    - Registers all agent nodes
    - Defines the edges (sequential + conditional)
    - Compiles the graph into a runnable pipeline

Graph topology:
    START
      │
    memory_load            ← Load conversation history
      │
    intent_classifier      ← Classify intent
      │
    retriever              ← RAG vector search
      │
    decision               ← Decide action
      │
    ┌─────────────┬─────────────────┐
    │             │                 │
  [call_tool]  [answer_from_rag]  [clarify]
    │             │                 │
  tool_agent     │                 │
    │             │                 │
    └─────────────┴─────────────────┘
                  │
           response_generator   ← Generate final answer
                  │
            memory_save         ← Persist conversation
                  │
                END
"""

import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph

from .agents.decision_agent import decision_agent
from .agents.intent_classifier import intent_classifier_agent
from .agents.memory_agent import memory_load_agent, memory_save_agent
from .agents.response_generator import response_generator_agent
from .agents.retriever import retriever_agent
from .agents.tool_agent import tool_agent
from .state import AgentState

logger = logging.getLogger(__name__)

# ── Node names (constants prevent typos in edge definitions) ──────────────────
NODE_MEMORY_LOAD = "memory_load"
NODE_INTENT = "intent_classifier"
NODE_RETRIEVER = "retriever"
NODE_DECISION = "decision"
NODE_TOOL = "tool_agent"
NODE_RESPONSE = "response_generator"
NODE_MEMORY_SAVE = "memory_save"


# ── Conditional edge function ─────────────────────────────────────────────────
def route_after_decision(
    state: AgentState,
) -> Literal["tool_agent", "response_generator"]:
    """
    Conditional routing after the Decision Agent.

    Routes to:
        - "tool_agent"          if action == "call_tool"
        - "response_generator"  for all other actions (answer_from_rag, clarify, escalate)

    This is the branching point of the A2A architecture — the Decision Agent
    tells the graph which path to take, and LangGraph enforces it.
    """
    action = state.get("action", "answer_from_rag")
    tool_request = state.get("tool_call_request")

    if action == "call_tool" and tool_request:
        logger.debug(f"[Router] action=call_tool → routing to tool_agent")
        return NODE_TOOL

    logger.debug(f"[Router] action={action} → routing to response_generator")
    return NODE_RESPONSE


def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph state machine.

    Returns:
        Compiled StateGraph ready for invocation
    """
    # ── Initialize graph with our shared state schema ─────────────────────
    graph = StateGraph(AgentState)

    # ── Register agent nodes ──────────────────────────────────────────────
    # Each node is a Python function that: (AgentState) → AgentState
    graph.add_node(NODE_MEMORY_LOAD, memory_load_agent)
    graph.add_node(NODE_INTENT, intent_classifier_agent)
    graph.add_node(NODE_RETRIEVER, retriever_agent)
    graph.add_node(NODE_DECISION, decision_agent)
    graph.add_node(NODE_TOOL, tool_agent)
    graph.add_node(NODE_RESPONSE, response_generator_agent)
    graph.add_node(NODE_MEMORY_SAVE, memory_save_agent)

    # ── Define edges ──────────────────────────────────────────────────────

    # Entry point
    graph.add_edge(START, NODE_MEMORY_LOAD)

    # Sequential pipeline: load → intent → retrieve → decide
    graph.add_edge(NODE_MEMORY_LOAD, NODE_INTENT)
    graph.add_edge(NODE_INTENT, NODE_RETRIEVER)
    graph.add_edge(NODE_RETRIEVER, NODE_DECISION)

    # Conditional branching after Decision Agent
    graph.add_conditional_edges(
        NODE_DECISION,
        route_after_decision,
        {
            NODE_TOOL: NODE_TOOL,             # call_tool path
            NODE_RESPONSE: NODE_RESPONSE,     # direct answer path
        },
    )

    # Tool Agent always flows to Response Generator
    graph.add_edge(NODE_TOOL, NODE_RESPONSE)

    # Response Generator → Memory Save → END
    graph.add_edge(NODE_RESPONSE, NODE_MEMORY_SAVE)
    graph.add_edge(NODE_MEMORY_SAVE, END)

    # ── Compile ───────────────────────────────────────────────────────────
    compiled = graph.compile()
    logger.info("LangGraph compiled successfully")
    return compiled


# ── Module-level compiled graph (lazy singleton) ──────────────────────────────
_graph = None


def get_graph():
    """Return or build the compiled graph singleton."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(
    user_message: str,
    session_id: str | None = None,
    verbose: bool = False,
) -> dict:
    """
    Primary entry point for processing a single customer message.

    Args:
        user_message: The customer's input text
        session_id: Optional session ID for conversation continuity.
                    If None, a new session is created automatically.
        verbose: If True, print intermediate state for debugging

    Returns:
        Dict with keys:
            - "response": str — the final response to show the customer
            - "intent": str — detected intent
            - "action": str — action taken
            - "session_id": str — session ID (important for multi-turn!)
            - "tool_result": dict | None — tool execution result if applicable
            - "error": str | None — error message if something went wrong
    """
    graph = get_graph()

    # Build initial state
    initial_state: AgentState = {
        "user_message": user_message.strip(),
        "session_id": session_id or "",
        "fallback_triggered": False,
    }

    try:
        # Run the graph — returns final AgentState
        final_state = graph.invoke(initial_state)

        if verbose:
            _print_debug_state(final_state)

        return {
            "response": final_state.get("final_response", "I'm sorry, I couldn't generate a response."),
            "intent": final_state.get("intent", "unknown"),
            "action": final_state.get("action", "unknown"),
            "session_id": final_state.get("session_id", ""),
            "confidence": final_state.get("intent_confidence", 0.0),
            "retrieved_docs": len(final_state.get("retrieved_docs", [])),
            "tool_result": final_state.get("tool_call_result"),
            "error": final_state.get("error"),
        }

    except Exception as e:
        logger.exception(f"Graph execution failed: {e}")
        return {
            "response": "I'm experiencing a technical issue right now. Please try again or call 1-800-555-0100.",
            "intent": "unknown",
            "action": "error",
            "session_id": session_id or "",
            "confidence": 0.0,
            "retrieved_docs": 0,
            "tool_result": None,
            "error": str(e),
        }


def _print_debug_state(state: AgentState) -> None:
    """Print a human-readable summary of the agent state for debugging."""
    print("\n" + "="*60)
    print("DEBUG: Agent State Summary")
    print("="*60)
    print(f"Session:    {state.get('session_id', '')[:8]}...")
    print(f"Intent:     {state.get('intent')} (conf: {state.get('intent_confidence', 0):.2f})")
    print(f"Entities:   {state.get('extracted_entities', {})}")
    print(f"Action:     {state.get('action')}")
    print(f"Reasoning:  {state.get('decision_reasoning', '')[:80]}")
    print(f"RAG docs:   {len(state.get('retrieved_docs', []))}")
    tool_result = state.get("tool_call_result")
    if tool_result:
        print(f"Tool:       {tool_result.get('tool_name')} → {'✓' if tool_result.get('success') else '✗'}")
    print(f"Response:   {state.get('final_response', '')[:120]}...")
    print("="*60 + "\n")
