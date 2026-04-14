"""
app.py
------
Interactive CLI for the Multi-Agent Customer Support System.

Features:
    - Multi-turn conversation (session maintained across turns)
    - Color-coded debug output
    - Special commands: /debug, /reset, /history, /quit
    - Graceful error handling

Run with:
    python app.py

Or with debug mode:
    python app.py --debug
"""

import argparse
import logging
import sys
import uuid

# ── Setup logging BEFORE importing graph modules ──────────────────────────────
logging.basicConfig(
    level=logging.WARNING,  # Suppress INFO logs for clean CLI experience
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# ── ANSI colors for terminal output ──────────────────────────────────────────
class Colors:
    BLUE   = "\033[94m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    GRAY   = "\033[90m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"

    @classmethod
    def supports_color(cls) -> bool:
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def colorize(text: str, color: str) -> str:
    if Colors.supports_color():
        return f"{color}{text}{Colors.RESET}"
    return text


BANNER = """
╔════════════════════════════════════════════════════════════╗
║   Multi-Agent Customer Support System                      ║
║   Powered by LangGraph + Gemma 4 + FAISS RAG     ║
╠════════════════════════════════════════════════════════════╣
║  Commands:                                                 ║
║    /debug    — Toggle debug info display                   ║
║    /reset    — Start a new session                         ║
║    /history  — Show conversation history                   ║
║    /quit     — Exit                                        ║
╚════════════════════════════════════════════════════════════╝
"""

SAMPLE_QUERIES = """
Try these example queries:
  • "What's your refund policy?"
  • "I want a refund for order ORD-12345"
  • "Book an installation service for 2025-09-15"
  • "Where is my order ORD-98765?"
  • "I want to speak to a manager!"
  • "What payment methods do you accept?"
"""


def print_debug_info(result: dict) -> None:
    """Print debug panel with agent internals."""
    print(colorize("\n┌─ Debug Info ─────────────────────────────────────", Colors.GRAY))
    print(colorize(f"│ Intent:     {result.get('intent', 'N/A')} (confidence: {result.get('confidence', 0):.0%})", Colors.GRAY))
    print(colorize(f"│ Action:     {result.get('action', 'N/A')}", Colors.GRAY))
    print(colorize(f"│ RAG docs:   {result.get('retrieved_docs', 0)} retrieved", Colors.GRAY))

    tool_result = result.get("tool_result")
    if tool_result:
        status = "✓ SUCCESS" if tool_result.get("success") else "✗ FAILED"
        tool_name = tool_result.get("tool_name", "N/A")
        print(colorize(f"│ Tool:       {tool_name} → {status}", Colors.GRAY))
        if tool_result.get("error"):
            print(colorize(f"│ Tool error: {tool_result['error']}", Colors.RED))

    error = result.get("error")
    if error:
        print(colorize(f"│ Error:      {error}", Colors.RED))

    print(colorize(f"│ Session:    {result.get('session_id', '')[:16]}...", Colors.GRAY))
    print(colorize("└──────────────────────────────────────────────────", Colors.GRAY))


def print_history(session_id: str) -> None:
    """Print conversation history for current session."""
    from multi_agent_support.memory.memory_store import get_memory
    memory = get_memory()
    history = memory.get_history(session_id)

    if not history:
        print(colorize("  (No conversation history yet)", Colors.GRAY))
        return

    print(colorize(f"\n  Conversation history ({len(history)} turns):", Colors.CYAN))
    for i, turn in enumerate(history, 1):
        role_color = Colors.BLUE if turn["role"] == "user" else Colors.GREEN
        role_label = "You  " if turn["role"] == "user" else "Agent"
        print(colorize(f"  [{i}] {role_label}: {turn['content'][:100]}...", role_color))


def run_interactive_session(debug: bool = False) -> None:
    """Main interactive conversation loop."""
    print(colorize(BANNER, Colors.CYAN))
    print(colorize(SAMPLE_QUERIES, Colors.GRAY))

    # Lazy import (allows time for Ollama connection check output)
    print(colorize("Initializing agents...", Colors.YELLOW), end=" ", flush=True)
    try:
        from multi_agent_support.graph import run_agent
        from multi_agent_support.rag.knowledge_base import get_knowledge_base

        # Pre-load knowledge base
        get_knowledge_base()
        print(colorize("✓ Ready!\n", Colors.GREEN))

    except Exception as e:
        print(colorize(f"✗ Failed!\n\nError: {e}", Colors.RED))
        print(colorize("Check your GEMINI_API_KEY in utils/llm_client.py", Colors.YELLOW))
        sys.exit(1)
    session_id = str(uuid.uuid4())
    debug_mode = debug

    print(colorize(f"Session ID: {session_id[:8]}...\n", Colors.GRAY))

    while True:
        # ── Get user input ─────────────────────────────────────────────────
        try:
            raw_input = input(colorize("You: ", Colors.BOLD + Colors.BLUE)).strip()
        except (KeyboardInterrupt, EOFError):
            print(colorize("\n\nGoodbye! 👋", Colors.CYAN))
            break

        if not raw_input:
            continue

        # ── Handle special commands ────────────────────────────────────────
        if raw_input.lower() == "/quit":
            print(colorize("Goodbye! 👋", Colors.CYAN))
            break

        elif raw_input.lower() == "/debug":
            debug_mode = not debug_mode
            state = "ON" if debug_mode else "OFF"
            print(colorize(f"  Debug mode: {state}", Colors.YELLOW))
            continue

        elif raw_input.lower() == "/reset":
            session_id = str(uuid.uuid4())
            print(colorize(f"  New session started: {session_id[:8]}...", Colors.YELLOW))
            continue

        elif raw_input.lower() == "/history":
            print_history(session_id)
            continue

        elif raw_input.lower() in ("/help", "/?"):
            print(colorize(SAMPLE_QUERIES, Colors.GRAY))
            continue

        # ── Process message through the agent graph ────────────────────────
        print(colorize("  Thinking...", Colors.GRAY), end="\r", flush=True)

        result = run_agent(
            user_message=raw_input,
            session_id=session_id,
            verbose=False,
        )

        # Update session_id (may be set if this was the first message)
        session_id = result.get("session_id", session_id)

        # ── Display response ───────────────────────────────────────────────
        print(" " * 20, end="\r")  # Clear "Thinking..." line
        print(colorize("Agent: ", Colors.BOLD + Colors.GREEN) + result["response"])

        # ── Debug panel ───────────────────────────────────────────────────
        if debug_mode:
            print_debug_info(result)

        print()  # Blank line for readability


def run_single_message(message: str, debug: bool = False) -> None:
    """
    Process a single message and print the result.
    Useful for scripting and testing.
    """
    from multi_agent_support.graph import run_agent
    from multi_agent_support.rag.knowledge_base import get_knowledge_base

    get_knowledge_base()
    result = run_agent(user_message=message, verbose=debug)

    print(f"Response: {result['response']}")
    if debug:
        print_debug_info(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-Agent Customer Support System (LangGraph + Ollama + FAISS)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show agent internals (intent, action, tool calls) after each response",
    )
    parser.add_argument(
        "--message",
        type=str,
        help="Process a single message and exit (non-interactive mode)",
    )
    args = parser.parse_args()

    if args.message:
        run_single_message(args.message, debug=args.debug)
    else:
        run_interactive_session(debug=args.debug)
