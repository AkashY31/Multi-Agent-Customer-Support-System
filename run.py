"""
run.py
------
Convenience launcher for the Multi-Agent Customer Support System.

Usage:
    python run.py                        # interactive chat mode
    python run.py --debug                # show agent internals per turn
    python run.py --message "..."        # single message, then exit

This script simply delegates to app.py, which lives inside the package.
Running from this directory ensures `multi_agent_support` is importable:
    from multi_agent_support.graph import run_agent          ✓
    from multi_agent_support.memory.memory_store import ...  ✓
"""

import sys
import os

# Ensure project root is on path so the package is importable
sys.path.insert(0, os.path.dirname(__file__))

from multi_agent_support.app import run_interactive_session, run_single_message
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-Agent Customer Support System"
    )
    parser.add_argument("--debug", action="store_true",
                        help="Show agent internals after each response")
    parser.add_argument("--message", type=str,
                        help="Process a single message and exit")
    args = parser.parse_args()

    if args.message:
        run_single_message(args.message, debug=args.debug)
    else:
        run_interactive_session(debug=args.debug)
