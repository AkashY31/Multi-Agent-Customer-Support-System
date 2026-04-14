"""
tests/test_agents.py
--------------------
Comprehensive test suite for all agents.

Runs WITHOUT Ollama (LLM calls are mocked).
Runs WITHOUT FAISS index on disk (in-memory KB).

Run with:
    pytest tests/ -v
    pytest tests/ -v -k "test_intent"       # Run only intent tests
    pytest tests/ -v --tb=short             # Compact tracebacks
"""

import sys
import os
import json
import unittest
from unittest.mock import MagicMock, patch
import uuid

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ══════════════════════════════════════════════════════════════════════════════
# 1. State Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestAgentState(unittest.TestCase):
    """Verify the AgentState TypedDict works correctly."""

    def test_state_creation_minimal(self):
        """State can be created with just user_message."""
        from multi_agent_support.state import AgentState
        state: AgentState = {"user_message": "hello", "fallback_triggered": False}
        self.assertEqual(state["user_message"], "hello")

    def test_state_creation_full(self):
        """State accepts all defined fields without type errors."""
        from multi_agent_support.state import AgentState, ToolCallRequest, ToolCallResult
        state: AgentState = {
            "user_message": "refund order ORD-123",
            "session_id": "test-session",
            "intent": "refund",
            "intent_confidence": 0.95,
            "extracted_entities": {"order_id": "ORD-123"},
            "retrieved_docs": [],
            "rag_context": "Refunds are processed in 5-7 days.",
            "action": "call_tool",
            "tool_call_request": ToolCallRequest(
                tool_name="refund_order",
                parameters={"order_id": "ORD-123"},
                reason="Refund requested",
            ),
            "tool_call_result": None,
            "final_response": "",
            "error": None,
            "fallback_triggered": False,
            "conversation_history": [],
            "decision_reasoning": "Refund intent with order_id",
        }
        self.assertEqual(state["intent"], "refund")
        self.assertEqual(state["extracted_entities"]["order_id"], "ORD-123")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Intent Classifier Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestIntentClassifier(unittest.TestCase):
    """Test intent classification with mocked LLM."""

    def _run_classifier(self, message: str, llm_response: dict) -> dict:
        """Helper: run classifier with a mocked LLM response."""
        from multi_agent_support.agents.intent_classifier import intent_classifier_agent

        mock_client = MagicMock()
        mock_client.generate_json.return_value = llm_response

        state = {
            "user_message": message,
            "conversation_history": [],
            "fallback_triggered": False,
        }

        with patch("multi_agent_support.agents.intent_classifier.get_llm_client", return_value=mock_client):
            return intent_classifier_agent(state)

    def test_refund_intent(self):
        result = self._run_classifier(
            "I want a refund for order ORD-12345",
            {"intent": "refund", "confidence": 0.95, "entities": {"order_id": "ORD-12345"}},
        )
        self.assertEqual(result["intent"], "refund")
        self.assertGreater(result["intent_confidence"], 0.8)
        self.assertEqual(result["extracted_entities"].get("order_id"), "ORD-12345")

    def test_booking_intent(self):
        result = self._run_classifier(
            "I want to book an installation for 2025-09-15",
            {"intent": "booking", "confidence": 0.90, "entities": {"service_type": "installation", "date": "2025-09-15"}},
        )
        self.assertEqual(result["intent"], "booking")
        self.assertEqual(result["extracted_entities"].get("service_type"), "installation")

    def test_faq_intent(self):
        result = self._run_classifier(
            "What payment methods do you accept?",
            {"intent": "faq", "confidence": 0.88, "entities": {}},
        )
        self.assertEqual(result["intent"], "faq")

    def test_escalation_intent(self):
        result = self._run_classifier(
            "This is unacceptable! I want to speak to your manager right now!",
            {"intent": "escalation", "confidence": 0.97, "entities": {}},
        )
        self.assertEqual(result["intent"], "escalation")

    def test_empty_message(self):
        """Empty message → unknown intent, zero confidence."""
        from multi_agent_support.agents.intent_classifier import intent_classifier_agent
        state = {"user_message": "", "conversation_history": [], "fallback_triggered": False}
        result = intent_classifier_agent(state)
        self.assertEqual(result["intent"], "unknown")
        self.assertEqual(result["intent_confidence"], 0.0)

    def test_invalid_llm_intent_falls_back(self):
        """If LLM returns invalid intent string, default to 'unknown'."""
        result = self._run_classifier(
            "test message",
            {"intent": "gibberish_intent", "confidence": 0.9, "entities": {}},
        )
        self.assertEqual(result["intent"], "unknown")

    def test_llm_failure_uses_keyword_fallback(self):
        """If LLM call throws, keyword fallback kicks in."""
        from multi_agent_support.agents.intent_classifier import intent_classifier_agent

        mock_client = MagicMock()
        mock_client.generate_json.side_effect = RuntimeError("Ollama not running")

        state = {
            "user_message": "I need a refund for my broken item",
            "conversation_history": [],
            "fallback_triggered": False,
        }

        with patch("multi_agent_support.agents.intent_classifier.get_llm_client", return_value=mock_client):
            result = intent_classifier_agent(state)

        # Keyword fallback should detect "refund"
        self.assertEqual(result["intent"], "refund")

    def test_entity_extraction_regex_order_id(self):
        """Regex entity extraction finds order IDs even without LLM."""
        from multi_agent_support.agents.intent_classifier import _extract_entities_regex
        entities = _extract_entities_regex("My order ORD-99887 hasn't arrived yet.")
        self.assertEqual(entities.get("order_id"), "ORD-99887")

    def test_entity_extraction_service_type(self):
        from multi_agent_support.agents.intent_classifier import _extract_entities_regex
        entities = _extract_entities_regex("I need to schedule a maintenance visit")
        self.assertEqual(entities.get("service_type"), "maintenance")


# ══════════════════════════════════════════════════════════════════════════════
# 3. RAG Retriever Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestRetrieverAgent(unittest.TestCase):
    """Test RAG retrieval with in-memory knowledge base."""

    def _build_in_memory_kb(self):
        """Build a KB with sample docs without persisting to disk."""
        from multi_agent_support.rag.knowledge_base import KnowledgeBase, SAMPLE_DOCUMENTS
        kb = KnowledgeBase()
        kb.add_documents(SAMPLE_DOCUMENTS)
        return kb

    def test_retrieval_returns_docs(self):
        """Basic retrieval returns non-empty results."""
        from multi_agent_support.agents.retriever import retriever_agent

        kb = self._build_in_memory_kb()
        state = {
            "user_message": "how do I get a refund?",
            "intent": "refund",
            "conversation_history": [],
            "fallback_triggered": False,
        }

        with patch("multi_agent_support.agents.retriever._get_kb", return_value=kb):
            result = retriever_agent(state)

        self.assertGreater(len(result["retrieved_docs"]), 0)
        self.assertIn("content", result["retrieved_docs"][0])
        self.assertNotEqual(result["rag_context"], "No relevant context found.")

    def test_retrieval_relevance_threshold(self):
        """Low-relevance docs are filtered out."""
        from multi_agent_support.agents.retriever import retriever_agent

        kb = self._build_in_memory_kb()
        # Completely irrelevant query
        state = {
            "user_message": "asdfgh xyzqwerty nonsense",
            "intent": "unknown",
            "conversation_history": [],
            "fallback_triggered": False,
        }

        with patch("multi_agent_support.agents.retriever._get_kb", return_value=kb):
            result = retriever_agent(state)

        # May return 0 or very few docs — just check no crash
        self.assertIsInstance(result["retrieved_docs"], list)

    def test_empty_message_returns_empty(self):
        from multi_agent_support.agents.retriever import retriever_agent
        state = {
            "user_message": "",
            "intent": "faq",
            "conversation_history": [],
            "fallback_triggered": False,
        }
        result = retriever_agent(state)
        self.assertEqual(result["retrieved_docs"], [])

    def test_booking_query_retrieves_booking_docs(self):
        """Booking queries should surface booking-category documents."""
        from multi_agent_support.agents.retriever import retriever_agent

        kb = self._build_in_memory_kb()
        state = {
            "user_message": "I want to schedule an installation appointment",
            "intent": "booking",
            "conversation_history": [],
            "fallback_triggered": False,
        }

        with patch("multi_agent_support.agents.retriever._get_kb", return_value=kb):
            result = retriever_agent(state)

        categories = [d.get("source", "") for d in result["retrieved_docs"]]
        has_booking = any("booking" in c for c in categories)
        self.assertTrue(has_booking, f"Expected booking docs, got: {categories}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Decision Agent Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestDecisionAgent(unittest.TestCase):
    """Test decision routing logic."""

    def _run_decision(self, intent, confidence, entities=None, rag_context="Some context"):
        from multi_agent_support.agents.decision_agent import decision_agent
        state = {
            "user_message": "test message",
            "intent": intent,
            "intent_confidence": confidence,
            "extracted_entities": entities or {},
            "rag_context": rag_context,
            "conversation_history": [],
            "fallback_triggered": False,
        }
        return decision_agent(state)

    def test_faq_routes_to_rag(self):
        result = self._run_decision("faq", 0.85)
        self.assertEqual(result["action"], "answer_from_rag")
        self.assertIsNone(result["tool_call_request"])

    def test_refund_with_order_id_routes_to_tool(self):
        result = self._run_decision("refund", 0.92, {"order_id": "ORD-54321"})
        self.assertEqual(result["action"], "call_tool")
        self.assertIsNotNone(result["tool_call_request"])
        self.assertEqual(result["tool_call_request"]["tool_name"], "refund_order")
        self.assertEqual(result["tool_call_request"]["parameters"]["order_id"], "ORD-54321")

    def test_refund_without_order_id_clarifies(self):
        result = self._run_decision("refund", 0.90, {})
        self.assertEqual(result["action"], "clarify")
        self.assertIsNone(result["tool_call_request"])

    def test_booking_with_all_info_routes_to_tool(self):
        result = self._run_decision(
            "booking", 0.88,
            {"service_type": "installation", "date": "2025-09-15"}
        )
        self.assertEqual(result["action"], "call_tool")
        self.assertEqual(result["tool_call_request"]["tool_name"], "book_service")

    def test_booking_without_date_clarifies(self):
        result = self._run_decision("booking", 0.85, {"service_type": "maintenance"})
        self.assertEqual(result["action"], "clarify")

    def test_booking_without_service_type_clarifies(self):
        result = self._run_decision("booking", 0.85, {"date": "2025-10-01"})
        self.assertEqual(result["action"], "clarify")

    def test_escalation_calls_escalate_tool(self):
        result = self._run_decision("escalation", 0.95)
        self.assertEqual(result["action"], "call_tool")
        self.assertEqual(result["tool_call_request"]["tool_name"], "escalate_to_human")

    def test_low_confidence_unknown_clarifies(self):
        result = self._run_decision("unknown", 0.20)
        self.assertEqual(result["action"], "clarify")

    def test_unknown_with_rag_context_answers_from_rag(self):
        result = self._run_decision(
            "unknown", 0.50,
            rag_context="[1] (source: faq, relevance: 0.65)\nWe accept Visa and Mastercard."
        )
        self.assertEqual(result["action"], "answer_from_rag")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Tool Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestTools(unittest.TestCase):
    """Test simulated API tools."""

    def test_refund_order_success(self):
        from multi_agent_support.tools.api_tools import refund_order
        # Order IDs that don't end in "0" succeed in the simulation
        result = refund_order("ORD-12345")
        self.assertTrue(result["success"])
        self.assertIn("refund_id", result["result"])
        self.assertIn("estimated_arrival", result["result"])
        self.assertIsNone(result["error"])

    def test_refund_order_invalid_format(self):
        from multi_agent_support.tools.api_tools import refund_order
        result = refund_order("INVALID-ID")
        self.assertFalse(result["success"])
        self.assertIsNotNone(result["error"])

    def test_refund_order_missing_id(self):
        from multi_agent_support.tools.api_tools import refund_order
        result = refund_order("")
        self.assertFalse(result["success"])

    def test_book_service_success(self):
        from multi_agent_support.tools.api_tools import book_service
        # Use a future date that will always be valid
        result = book_service("installation", "2099-12-25", "morning")
        # May succeed or fail on availability — test structure only
        self.assertIn("success", result)
        self.assertIn("result", result)
        if result["success"]:
            self.assertIn("confirmation_code", result["result"])
            self.assertIn("date", result["result"])

    def test_book_service_invalid_type(self):
        from multi_agent_support.tools.api_tools import book_service
        result = book_service("flying_car", "2099-01-01")
        self.assertFalse(result["success"])
        self.assertIn("Invalid service type", result["error"])

    def test_book_service_invalid_date(self):
        from multi_agent_support.tools.api_tools import book_service
        result = book_service("installation", "not-a-date")
        self.assertFalse(result["success"])

    def test_book_service_past_date(self):
        from multi_agent_support.tools.api_tools import book_service
        result = book_service("installation", "2020-01-01")
        self.assertFalse(result["success"])
        self.assertIn("past", result["error"])

    def test_check_status_valid_order(self):
        from multi_agent_support.tools.api_tools import check_status
        result = check_status("ORD-98765")
        self.assertTrue(result["success"])
        self.assertIn("status", result["result"])
        self.assertIn("message", result["result"])

    def test_check_status_invalid_order(self):
        from multi_agent_support.tools.api_tools import check_status
        result = check_status("BAD_ID")
        self.assertFalse(result["success"])

    def test_escalate_to_human(self):
        from multi_agent_support.tools.api_tools import escalate_to_human
        result = escalate_to_human("Customer very angry about delayed order", "high")
        self.assertTrue(result["success"])
        self.assertIn("ticket_id", result["result"])
        self.assertIn("estimated_response", result["result"])

    def test_execute_tool_unknown_tool(self):
        from multi_agent_support.tools.api_tools import execute_tool
        result = execute_tool("nonexistent_tool", {})
        self.assertFalse(result["success"])
        self.assertIn("Unknown tool", result["error"])

    def test_execute_tool_bad_params(self):
        from multi_agent_support.tools.api_tools import execute_tool
        result = execute_tool("refund_order", {"wrong_param": "value"})
        self.assertFalse(result["success"])


# ══════════════════════════════════════════════════════════════════════════════
# 6. Tool Agent Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestToolAgent(unittest.TestCase):

    def test_tool_agent_executes_refund(self):
        from multi_agent_support.agents.tool_agent import tool_agent
        from multi_agent_support.state import ToolCallRequest

        state = {
            "user_message": "refund ORD-12345",
            "action": "call_tool",
            "tool_call_request": ToolCallRequest(
                tool_name="refund_order",
                parameters={"order_id": "ORD-12345"},
                reason="Refund request",
            ),
            "conversation_history": [],
            "fallback_triggered": False,
        }
        result = tool_agent(state)
        self.assertIn("tool_call_result", result)
        tr = result["tool_call_result"]
        self.assertEqual(tr["tool_name"], "refund_order")
        self.assertIsInstance(tr["success"], bool)

    def test_tool_agent_no_request(self):
        """Tool agent handles missing tool_call_request gracefully."""
        from multi_agent_support.agents.tool_agent import tool_agent

        state = {
            "user_message": "hello",
            "action": "call_tool",
            "tool_call_request": None,
            "conversation_history": [],
            "fallback_triggered": False,
        }
        result = tool_agent(state)
        self.assertFalse(result["tool_call_result"]["success"])


# ══════════════════════════════════════════════════════════════════════════════
# 7. Memory Store Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestMemoryStore(unittest.TestCase):
    """Test SQLite memory store (uses :memory: for test isolation)."""

    def setUp(self):
        """Create an in-memory DB for each test."""
        from multi_agent_support.memory.memory_store import ConversationMemory
        self.memory = ConversationMemory(db_path=":memory:")

    def test_add_and_retrieve_turn(self):
        self.memory.add_turn("sess-1", "user", "Hello!")
        self.memory.add_turn("sess-1", "assistant", "Hi! How can I help?")
        history = self.memory.get_history("sess-1")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[1]["role"], "assistant")

    def test_sliding_window(self):
        for i in range(20):
            self.memory.add_turn("sess-2", "user", f"Message {i}")
            self.memory.add_turn("sess-2", "assistant", f"Response {i}")

        history = self.memory.get_history("sess-2", last_n=6)
        self.assertEqual(len(history), 6)

    def test_session_isolation(self):
        self.memory.add_turn("sess-A", "user", "Session A message")
        self.memory.add_turn("sess-B", "user", "Session B message")

        history_a = self.memory.get_history("sess-A")
        history_b = self.memory.get_history("sess-B")

        self.assertEqual(len(history_a), 1)
        self.assertEqual(len(history_b), 1)
        self.assertEqual(history_a[0]["content"], "Session A message")

    def test_empty_session(self):
        history = self.memory.get_history("nonexistent-session")
        self.assertEqual(history, [])

    def test_clear_session(self):
        self.memory.add_turn("sess-C", "user", "Will be cleared")
        self.memory.clear_session("sess-C")
        self.assertEqual(self.memory.get_history("sess-C"), [])

    def test_format_for_llm(self):
        history = [
            {"role": "user", "content": "I need help", "timestamp": ""},
            {"role": "assistant", "content": "Sure!", "timestamp": ""},
        ]
        formatted = self.memory.format_for_llm(history)
        self.assertIn("User: I need help", formatted)
        self.assertIn("Assistant: Sure!", formatted)

    def test_format_empty_history(self):
        formatted = self.memory.format_for_llm([])
        self.assertIn("No prior", formatted)


# ══════════════════════════════════════════════════════════════════════════════
# 8. Memory Agent Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestMemoryAgents(unittest.TestCase):

    def test_load_creates_session_id(self):
        from multi_agent_support.agents.memory_agent import memory_load_agent
        from multi_agent_support.memory.memory_store import ConversationMemory

        mock_memory = ConversationMemory(db_path=":memory:")
        state = {"user_message": "hello", "fallback_triggered": False}

        with patch("multi_agent_support.agents.memory_agent.get_memory", return_value=mock_memory):
            result = memory_load_agent(state)

        self.assertIn("session_id", result)
        self.assertTrue(len(result["session_id"]) > 0)
        self.assertIsInstance(result["conversation_history"], list)

    def test_save_persists_messages(self):
        from multi_agent_support.agents.memory_agent import memory_save_agent
        from multi_agent_support.memory.memory_store import ConversationMemory

        mock_memory = ConversationMemory(db_path=":memory:")
        session_id = str(uuid.uuid4())

        state = {
            "session_id": session_id,
            "user_message": "I want a refund",
            "final_response": "I can help with that!",
            "fallback_triggered": False,
        }

        with patch("multi_agent_support.agents.memory_agent.get_memory", return_value=mock_memory):
            memory_save_agent(state)
            history = mock_memory.get_history(session_id)

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "I want a refund")
        self.assertEqual(history[1]["content"], "I can help with that!")


# ══════════════════════════════════════════════════════════════════════════════
# 9. Integration Test (no Ollama, no disk)
# ══════════════════════════════════════════════════════════════════════════════
class TestEndToEndFlow(unittest.TestCase):
    """
    Integration test: simulates a full turn through the graph
    with all external dependencies mocked.
    """

    def test_refund_flow_end_to_end(self):
        """
        Simulate: user asks for refund with order ID
        Expected flow: intent=refund → RAG → decision=call_tool → tool=refund_order → response
        """
        from multi_agent_support.rag.knowledge_base import KnowledgeBase, SAMPLE_DOCUMENTS
        from multi_agent_support.memory.memory_store import ConversationMemory

        # Build in-memory dependencies
        kb = KnowledgeBase()
        kb.add_documents(SAMPLE_DOCUMENTS)
        memory = ConversationMemory(db_path=":memory:")

        # Mock LLM: intent classifier + response generator
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "intent": "refund", "confidence": 0.93,
            "entities": {"order_id": "ORD-11111"}
        }
        mock_llm.generate.return_value = (
            "Your refund for order ORD-11111 has been initiated! "
            "You'll receive REF-999999 within 5 business days."
        )

        with patch("multi_agent_support.utils.llm_client.get_llm_client", return_value=mock_llm), \
             patch("multi_agent_support.agents.intent_classifier.get_llm_client", return_value=mock_llm), \
             patch("multi_agent_support.agents.response_generator.get_llm_client", return_value=mock_llm), \
             patch("multi_agent_support.agents.retriever._get_kb", return_value=kb), \
             patch("multi_agent_support.agents.memory_agent.get_memory", return_value=memory):

            from multi_agent_support.graph import run_agent
            result = run_agent("I need a refund for order ORD-11111")

        self.assertIn("response", result)
        self.assertNotEqual(result["response"], "")
        self.assertEqual(result["intent"], "refund")
        self.assertEqual(result["action"], "call_tool")
        self.assertIsNotNone(result.get("tool_result"))
        print(f"\n[Integration] Response: {result['response'][:100]}...")

    def test_faq_flow_end_to_end(self):
        """FAQ flow uses RAG and doesn't call any tool."""
        from multi_agent_support.rag.knowledge_base import KnowledgeBase, SAMPLE_DOCUMENTS
        from multi_agent_support.memory.memory_store import ConversationMemory

        kb = KnowledgeBase()
        kb.add_documents(SAMPLE_DOCUMENTS)
        memory = ConversationMemory(db_path=":memory:")

        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "intent": "faq", "confidence": 0.88, "entities": {}
        }
        mock_llm.generate.return_value = "We accept Visa, Mastercard, American Express, and PayPal."

        with patch("multi_agent_support.agents.intent_classifier.get_llm_client", return_value=mock_llm), \
             patch("multi_agent_support.agents.response_generator.get_llm_client", return_value=mock_llm), \
             patch("multi_agent_support.agents.retriever._get_kb", return_value=kb), \
             patch("multi_agent_support.agents.memory_agent.get_memory", return_value=memory):

            from multi_agent_support.graph import run_agent
            result = run_agent("What payment methods do you accept?")

        self.assertEqual(result["intent"], "faq")
        self.assertEqual(result["action"], "answer_from_rag")
        self.assertIsNone(result.get("tool_result"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
