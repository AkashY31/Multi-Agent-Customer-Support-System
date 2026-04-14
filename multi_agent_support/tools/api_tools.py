"""
tools/api_tools.py
------------------
Simulated backend API tools used by the Tool Agent.

Each tool is a pure function that:
    1. Accepts typed parameters
    2. Validates inputs
    3. Returns a structured dict result (success/failure + payload)
    4. Raises descriptive errors on bad input

In production: replace the simulated logic with real API calls
(Stripe for refunds, Calendly/Cal.com for bookings, your order DB for status).

Design pattern: Every tool follows the same return contract:
    {
        "success": bool,
        "result": dict,   # on success
        "error": str,     # on failure (None if success)
    }
"""

import logging
import random
import re
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


# ── Tool Registry ─────────────────────────────────────────────────────────────
# Maps tool names (as the Decision Agent knows them) to callables.
# This is what the Tool Agent uses to dispatch.
TOOL_REGISTRY: dict = {}


def register_tool(name: str):
    """Decorator to register a function in TOOL_REGISTRY."""
    def decorator(fn):
        TOOL_REGISTRY[name] = fn
        return fn
    return decorator


# ── Tool: refund_order ────────────────────────────────────────────────────────
@register_tool("refund_order")
def refund_order(order_id: str, reason: Optional[str] = None) -> dict:
    """
    Simulate initiating a refund for an order.

    Args:
        order_id: Format ORD-XXXXXXXX (e.g., "ORD-20241234")
        reason: Optional customer-provided reason

    Returns:
        {"success": bool, "result": {...}, "error": str | None}
    """
    logger.info(f"[Tool] refund_order called: order_id={order_id}")

    # ── Validation ─────────────────────────────────────────────────────────
    if not order_id or not isinstance(order_id, str):
        return {"success": False, "result": {}, "error": "order_id is required"}

    # Normalize format
    order_id = order_id.strip().upper()
    if not re.match(r"^ORD-\w+$", order_id):
        return {
            "success": False,
            "result": {},
            "error": f"Invalid order ID format: '{order_id}'. Expected format: ORD-XXXXXXXX",
        }

    # ── Simulate refund eligibility check ─────────────────────────────────
    # In production: query your order management system
    # Simulate: 10% of orders are past the 30-day window
    is_eligible = not order_id.endswith("0")  # Simple sim logic

    if not is_eligible:
        return {
            "success": False,
            "result": {"order_id": order_id},
            "error": "Refund window expired. Orders must be refunded within 30 days of purchase.",
        }

    # ── Simulate successful refund ─────────────────────────────────────────
    refund_id = f"REF-{random.randint(100000, 999999)}"
    estimated_date = (datetime.now() + timedelta(days=random.randint(3, 7))).strftime("%B %d, %Y")

    return {
        "success": True,
        "result": {
            "order_id": order_id,
            "refund_id": refund_id,
            "status": "initiated",
            "estimated_arrival": estimated_date,
            "method": "original payment method",
            "reason": reason or "Customer request",
        },
        "error": None,
    }


# ── Tool: book_service ────────────────────────────────────────────────────────
@register_tool("book_service")
def book_service(
    service_type: str,
    preferred_date: str,
    time_slot: Optional[str] = "morning",
) -> dict:
    """
    Simulate booking a service appointment.

    Args:
        service_type: One of "installation", "maintenance", "consultation"
        preferred_date: ISO format date string (YYYY-MM-DD)
        time_slot: "morning" (8am-12pm), "afternoon" (12pm-5pm), "evening" (5pm-8pm)

    Returns:
        {"success": bool, "result": {...}, "error": str | None}
    """
    logger.info(f"[Tool] book_service: type={service_type}, date={preferred_date}")

    # ── Validation ─────────────────────────────────────────────────────────
    valid_services = ["installation", "maintenance", "consultation"]
    if service_type.lower() not in valid_services:
        return {
            "success": False,
            "result": {},
            "error": f"Invalid service type '{service_type}'. Choose from: {valid_services}",
        }

    try:
        booking_date = datetime.strptime(preferred_date, "%Y-%m-%d")
    except ValueError:
        return {
            "success": False,
            "result": {},
            "error": f"Invalid date format '{preferred_date}'. Use YYYY-MM-DD.",
        }

    if booking_date < datetime.now():
        return {
            "success": False,
            "result": {},
            "error": "Cannot book a service in the past.",
        }

    # ── Simulate availability check ─────────────────────────────────────
    # Simulate: 15% chance the slot is unavailable
    slot_available = random.random() > 0.15

    if not slot_available:
        next_available = (booking_date + timedelta(days=2)).strftime("%Y-%m-%d")
        return {
            "success": False,
            "result": {"suggested_alternative": next_available},
            "error": f"Slot unavailable on {preferred_date}. Next available: {next_available}",
        }

    # ── Confirm booking ────────────────────────────────────────────────────
    confirmation_code = f"BK-{random.randint(10000, 99999)}"
    time_windows = {
        "morning": "8:00 AM – 12:00 PM",
        "afternoon": "12:00 PM – 5:00 PM",
        "evening": "5:00 PM – 8:00 PM",
    }
    time_window = time_windows.get(time_slot.lower(), "8:00 AM – 12:00 PM")

    return {
        "success": True,
        "result": {
            "confirmation_code": confirmation_code,
            "service_type": service_type,
            "date": booking_date.strftime("%A, %B %d, %Y"),
            "time_window": time_window,
            "duration": "60-90 minutes",
            "notes": "A technician will call you 30 minutes before arrival.",
        },
        "error": None,
    }


# ── Tool: check_status ────────────────────────────────────────────────────────
@register_tool("check_status")
def check_status(order_id: str) -> dict:
    """
    Simulate looking up the current status of an order.

    Args:
        order_id: Format ORD-XXXXXXXX

    Returns:
        {"success": bool, "result": {...}, "error": str | None}
    """
    logger.info(f"[Tool] check_status: order_id={order_id}")

    order_id = order_id.strip().upper()
    if not re.match(r"^ORD-\w+$", order_id):
        return {
            "success": False,
            "result": {},
            "error": f"Invalid order ID: '{order_id}'",
        }

    # ── Simulate status lookup ─────────────────────────────────────────────
    statuses = [
        {
            "status": "processing",
            "message": "Your order is being prepared at our warehouse.",
            "eta": "Ships within 1 business day",
        },
        {
            "status": "shipped",
            "message": "Your order is on the way!",
            "tracking_number": f"TRK{random.randint(1000000, 9999999)}",
            "eta": "Estimated delivery in 2-3 days",
        },
        {
            "status": "out_for_delivery",
            "message": "Your order is out for delivery today.",
            "eta": "By 8:00 PM today",
        },
        {
            "status": "delivered",
            "message": "Your order was delivered.",
            "delivered_at": "Front door",
        },
    ]

    # Deterministic-ish based on order_id length (for demo consistency)
    status = statuses[len(order_id) % len(statuses)]

    return {
        "success": True,
        "result": {"order_id": order_id, **status},
        "error": None,
    }


# ── Tool: escalate_to_human ───────────────────────────────────────────────────
@register_tool("escalate_to_human")
def escalate_to_human(
    reason: str,
    priority: str = "normal",
    session_id: Optional[str] = None,
) -> dict:
    """
    Simulate creating a human escalation ticket.

    Args:
        reason: Why escalation is needed
        priority: "normal", "high", "urgent"
        session_id: Conversation session ID for context lookup

    Returns:
        {"success": bool, "result": {...}, "error": str | None}
    """
    logger.info(f"[Tool] escalate_to_human: reason={reason[:50]}...")

    ticket_id = f"ESC-{random.randint(10000, 99999)}"
    eta_map = {"urgent": "< 1 hour", "high": "2-4 hours", "normal": "4-8 hours"}

    return {
        "success": True,
        "result": {
            "ticket_id": ticket_id,
            "status": "open",
            "priority": priority,
            "estimated_response": eta_map.get(priority, "4-8 hours"),
            "message": "A senior support agent will contact you via email or phone.",
            "reason": reason,
        },
        "error": None,
    }


def execute_tool(tool_name: str, parameters: dict) -> dict:
    """
    Dispatch a tool call by name.

    Args:
        tool_name: Name from TOOL_REGISTRY
        parameters: Keyword arguments to pass to the tool

    Returns:
        Tool result dict (always contains "success", "result", "error")
    """
    tool_fn = TOOL_REGISTRY.get(tool_name)
    if tool_fn is None:
        available = list(TOOL_REGISTRY.keys())
        return {
            "success": False,
            "result": {},
            "error": f"Unknown tool '{tool_name}'. Available: {available}",
        }

    try:
        return tool_fn(**parameters)
    except TypeError as e:
        # Wrong parameters passed
        return {
            "success": False,
            "result": {},
            "error": f"Tool '{tool_name}' parameter error: {e}",
        }
    except Exception as e:
        logger.exception(f"Tool '{tool_name}' raised unexpected error")
        return {
            "success": False,
            "result": {},
            "error": f"Tool execution failed: {str(e)}",
        }
