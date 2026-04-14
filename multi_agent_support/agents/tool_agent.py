"""
agents/tool_agent.py
--------------------
Tool Agent (Node 4 in LangGraph — conditional)

Responsibilities:
    - Execute the ToolCallRequest populated by the Decision Agent
    - Dispatch to the correct tool in TOOL_REGISTRY
    - Wrap results in a ToolCallResult for the Response Generator
    - Handle tool failures gracefully (never crashes the pipeline)

This node is ONLY invoked when action == "call_tool".
The LangGraph conditional edge skips it for other actions.
"""

import logging

from ..state import AgentState, ToolCallResult
from ..tools.api_tools import execute_tool

logger = logging.getLogger(__name__)


def tool_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Tool Agent (Action Executor).

    Reads:  state["tool_call_request"]
    Writes: state["tool_call_result"]

    Args:
        state: Shared AgentState

    Returns:
        Updated AgentState with tool execution result
    """
    tool_request = state.get("tool_call_request")

    if not tool_request:
        logger.warning("[ToolAgent] Invoked but no tool_call_request found in state")
        return {
            **state,
            "tool_call_result": ToolCallResult(
                tool_name="none",
                success=False,
                result={},
                error="Tool agent invoked without a tool call request",
            ),
        }

    tool_name = tool_request.get("tool_name", "")
    parameters = tool_request.get("parameters", {})

    logger.info(f"[ToolAgent] Executing tool='{tool_name}' params={parameters}")

    # ── Execute the tool ───────────────────────────────────────────────────
    try:
        raw_result = execute_tool(tool_name, parameters)

        result = ToolCallResult(
            tool_name=tool_name,
            success=raw_result.get("success", False),
            result=raw_result.get("result", {}),
            error=raw_result.get("error"),
        )

        if result["success"]:
            logger.info(f"[ToolAgent] Tool '{tool_name}' succeeded: {result['result']}")
        else:
            logger.warning(f"[ToolAgent] Tool '{tool_name}' failed: {result['error']}")

    except Exception as e:
        logger.exception(f"[ToolAgent] Unexpected error running '{tool_name}'")
        result = ToolCallResult(
            tool_name=tool_name,
            success=False,
            result={},
            error=f"Unexpected tool error: {str(e)}",
        )

    return {
        **state,
        "tool_call_result": result,
    }
