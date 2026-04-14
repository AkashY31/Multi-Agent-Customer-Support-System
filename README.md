# Multi-Agent Customer Support System

> **Production-grade** multi-agent AI chatbot using **LangGraph** orchestration,  
> **Google Gemma 4** via Google AI Studio (free API, no local install), **FAISS** vector search (RAG), and **A2A communication**.

---

## Architecture Overview

```
User Message
     │
     ▼
┌─────────────────────────────────────────────────────────────┐
│                  LangGraph State Machine                     │
│                                                              │
│  [1] Memory Load Agent      ← load conversation history     │
│       │                                                      │
│  [2] Intent Classifier      ← faq/refund/booking/escalation │
│       │                                                      │
│  [3] RAG Retriever Agent    ← FAISS top-k semantic search   │
│       │                                                      │
│  [4] Decision Agent         ← route to action               │
│       │                                                      │
│   ┌───┴──────────────────┐                                  │
│   │                      │                                  │
│  [5a] Tool Agent          [5b] (skip — direct RAG answer)   │
│   refund / book / status                                     │
│   escalate_to_human                                          │
│   │                      │                                  │
│   └───────────┬──────────┘                                  │
│               │                                              │
│  [6] Response Generator    ← Google Gemma 4 API             │
│               │                                              │
│  [7] Memory Save Agent     ← persist to SQLite              │
└───────────────┼─────────────────────────────────────────────┘
                │
           Final Response
```

### A2A Communication Pattern

Each agent is an **independent node** that:
1. Reads fields from the shared `AgentState`
2. Does its work (LLM call, vector search, tool call)
3. Writes its outputs back to `AgentState`
4. Returns the enriched state to LangGraph

No agent calls another agent directly — they communicate **exclusively through state**.

---

## Project Structure

```
multi_agent_support_project/          ← project root (run everything from here)
│
├── run.py                            # Main entry point — run this to start
├── setup.py                          # For pip install -e .
├── requirements.txt                  # All dependencies
├── README.md                         # This file
│
└── multi_agent_support/              # The importable Python package
    ├── state.py                      # Shared AgentState TypedDict
    ├── graph.py                      # LangGraph graph definition + run_agent()
    ├── app.py                        # Interactive CLI
    │
    ├── agents/
    │   ├── intent_classifier.py      # Intent classification (Gemma API + keyword fallback)
    │   ├── retriever.py              # RAG vector search agent
    │   ├── decision_agent.py         # Routing + tool call construction
    │   ├── tool_agent.py             # Tool execution dispatcher
    │   ├── response_generator.py     # Final response generation (Gemma API)
    │   └── memory_agent.py           # Load/save conversation history
    │
    ├── tools/
    │   └── api_tools.py              # Simulated APIs: refund, booking, status, escalate
    │
    ├── rag/
    │   ├── knowledge_base.py         # FAISS vector store + sample documents
    │   └── chroma_knowledge_base.py  # ChromaDB alternative
    │
    ├── memory/
    │   └── memory_store.py           # SQLite conversation persistence
    │
    ├── utils/
    │   └── llm_client.py             # Google Gemma 4 API client (Google AI Studio)
    │
    └── tests/
        └── test_agents.py            # pytest test suite
```

---

## Setup Instructions

### Step 1: Get a Free Google AI Studio API Key

No download required. No local server. Just an API key.

1. Go to **https://aistudio.google.com/apikey**
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the key — it looks like `AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXX`

> **Free tier limits:** 1,500 requests/day and 1 million tokens/day — more than enough for development and moderate production use.

---

### Step 2: Add Your API Key to the Project

Open `multi_agent_support/utils/llm_client.py` and replace the placeholder on line 17:

```python
# Before
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"

# After
GEMINI_API_KEY = "AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXX"   # your real key
```

> **Security tip:** For production, load it from an environment variable instead:
> ```python
> import os
> GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
> ```
> Then set it in your terminal: `set GEMINI_API_KEY=AIzaSy...` (Windows) or `export GEMINI_API_KEY=AIzaSy...` (Mac/Linux)

---

### Step 3: Create a Virtual Environment

```bash
# Navigate to the project root
cd multi_agent_support_project

# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
```

---

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `google-generativeai` — Google AI Studio SDK for Gemma 4
- `langgraph` + `langchain-core` — agent orchestration
- `faiss-cpu` — vector similarity search
- `sentence-transformers` — local embeddings (downloads ~90MB model on first run)
- `numpy`, `typing-extensions` — supporting libraries

Verify key packages installed correctly:

```bash
# Check FAISS
python -c "import faiss; print('FAISS OK:', faiss.__version__)"

# Check Google AI SDK
python -c "import google.generativeai; print('Gemma SDK OK')"

# Check sentence-transformers (downloads model on first run — normal)
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); print('Embeddings OK')"
```

---

### Step 5: Build the Knowledge Base

```bash
python -c "
from multi_agent_support.rag.knowledge_base import get_knowledge_base
kb = get_knowledge_base(force_rebuild=True)
print(f'Knowledge base ready: {kb.index.ntotal} documents indexed')
"
```

This creates a FAISS index from the 15 built-in sample documents covering FAQ, refund policy, booking, and escalation topics. Run this once — the index is saved to disk and loaded automatically on future runs.

---

### Step 6: Run the System

```bash
# Interactive chat mode
python run.py

# With debug info — shows intent, action, tool calls after each response
python run.py --debug

# Single message and exit
python run.py --message "What is your refund policy?"
```

---

### Step 7: Run Tests

```bash
pytest multi_agent_support/tests/ -v

# Run only specific test groups
pytest multi_agent_support/tests/ -v -k "test_intent"       # intent tests only
pytest multi_agent_support/tests/ -v -k "integration"       # integration tests only
pytest multi_agent_support/tests/ -v --tb=short             # compact output
```

> The test suite does **not** require your API key — all LLM calls are mocked.

---

## Example Conversations

### FAQ Query
```
You:   What payment methods do you accept?
Agent: We accept Visa, Mastercard, American Express, PayPal, and Apple Pay.
       All transactions are secured with 256-bit SSL encryption.
```

### Refund with Order ID
```
You:   I want a refund for order ORD-12345
Agent: Your refund has been initiated!
       • Refund ID: REF-847291
       • Estimated arrival: 5-7 business days to your original payment method
       • You'll receive a confirmation email shortly.
```

### Refund without Order ID (clarification flow)
```
You:   I need a refund
Agent: I'd be happy to help process your refund! Could you please provide
       your order ID? It should be in the format ORD-XXXXX and can be found
       in your order confirmation email.
```

### Service Booking
```
You:   Book an installation for 2025-09-15
Agent: Your installation appointment is confirmed!
       • Confirmation: BK-83921
       • Date: Monday, September 15, 2025
       • Time: 8:00 AM – 12:00 PM
       • A technician will call you 30 minutes before arrival.
```

### Escalation
```
You:   This is ridiculous! I want to speak to a manager immediately!
Agent: I sincerely apologize for the frustration you're experiencing.
       I've escalated your case to our senior support team.
       • Ticket ID: ESC-47291
       • Priority: High
       • Expected response: within 2-4 hours
       A senior agent will contact you via email or phone.
```

### Order Status
```
You:   Where is my order ORD-98765?
Agent: Your order ORD-98765 is currently out for delivery!
       Your package is on its way and should arrive by 8:00 PM today.
```

### Multi-turn (session memory)
```
You:    I need help with a refund
Agent:  Could you provide your order ID?

You:    ORD-55544
Agent:  Your refund for ORD-55544 has been initiated! REF-123456 will
        arrive within 5 business days.

You:    How long does that normally take?
Agent:  Refunds typically take 5-7 business days to appear on your
        original payment method.
```

---

## Configuration Reference

### Changing the Gemma Model

Open `utils/llm_client.py` and update line 18:

```python
# Default — good balance of speed and quality (free on AI Studio)
DEFAULT_MODEL = "gemma-3-27b-it"

# Faster, lighter option
DEFAULT_MODEL = "gemma-3-12b-it"

# Most capable
DEFAULT_MODEL = "gemma-3-27b-it"
```

All available models: https://aistudio.google.com/models

### Using a Different Free LLM Provider

**OpenRouter** (free credits, many models):
```python
# In utils/llm_client.py — swap to OpenRouter
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="YOUR_OPENROUTER_KEY",
)
response = client.chat.completions.create(
    model="google/gemma-3-27b-it:free",
    messages=[{"role": "user", "content": prompt}]
)
```

**Ollama (local, fully offline):**
If you prefer no API dependency at all, install Ollama from https://ollama.com/download, then revert `utils/llm_client.py` to use the `OllamaClient` class and run:
```bash
ollama pull gemma4
ollama serve
```

### Adjusting RAG Parameters

Edit `agents/retriever.py`:
```python
TOP_K = 4                  # Number of docs retrieved per query
RELEVANCE_THRESHOLD = 0.2  # Min cosine similarity to include a doc (0.0–1.0)
MAX_CONTEXT_CHARS = 3000   # Max context characters passed to the LLM
```

### Memory Window Size

Edit `agents/memory_agent.py`:
```python
HISTORY_WINDOW = 10        # Number of past conversation turns to load
```

### Adding Custom Knowledge Documents

Edit `rag/knowledge_base.py` → `SAMPLE_DOCUMENTS` list:

```python
{
    "content": "Your custom FAQ or policy text here...",
    "source": "faq/custom-topic",
    "category": "faq",   # One of: faq, refund, booking, escalation
},
```

Then rebuild the index:
```bash
python -c "
from multi_agent_support.rag.knowledge_base import get_knowledge_base
get_knowledge_base(force_rebuild=True)
"
```

---

## Extending to Production

### Replace Simulated Tools with Real APIs

**Stripe (refunds):**
```python
# tools/api_tools.py
import stripe
stripe.api_key = os.getenv("STRIPE_SECRET_KEY")

@register_tool("refund_order")
def refund_order(order_id: str, reason: str = None) -> dict:
    charge_id = lookup_charge_by_order(order_id)  # your DB lookup
    refund = stripe.Refund.create(charge=charge_id)
    return {"success": True, "result": {"refund_id": refund.id}, "error": None}
```

**Cal.com (bookings):**
```python
@register_tool("book_service")
def book_service(service_type: str, preferred_date: str, time_slot: str) -> dict:
    import requests
    response = requests.post(
        "https://api.cal.com/v1/bookings",
        json={"eventTypeId": EVENT_TYPE_MAP[service_type], "start": preferred_date},
        headers={"Authorization": f"Bearer {CAL_API_KEY}"}
    )
    return {"success": True, "result": response.json(), "error": None}
```

### Scale the RAG Knowledge Base

**Load from PDFs:**
```python
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_pdf_documents(pdf_path: str) -> list[dict]:
    reader = PdfReader(pdf_path)
    text = "\n".join(page.extract_text() for page in reader.pages)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)
    return [{"content": c, "source": pdf_path, "category": "faq"} for c in chunks]
```

**Load from a database:**
```python
def load_from_db(conn) -> list[dict]:
    rows = conn.execute("SELECT content, category FROM knowledge_articles").fetchall()
    return [{"content": r[0], "source": "db", "category": r[1]} for r in rows]
```

### Add New Intents

1. Add to `IntentType` in `state.py`:
   ```python
   IntentType = Literal["faq", "refund", "booking", "escalation", "complaint", "unknown"]
   ```

2. Add routing logic in `agents/decision_agent.py`:
   ```python
   if intent == "complaint":
       return "call_tool", ToolCallRequest(
           tool_name="create_complaint_ticket",
           parameters={"text": state["user_message"]},
           reason="Complaint intent detected",
       ), "Creating complaint ticket"
   ```

3. Add the tool in `tools/api_tools.py`
4. Add sample docs in `rag/knowledge_base.py`
5. Update the intent classifier system prompt in `agents/intent_classifier.py`

### Add a Web API (FastAPI)

```python
# api_server.py — place at project root alongside run.py
from fastapi import FastAPI
from pydantic import BaseModel
from multi_agent_support.graph import run_agent

app = FastAPI(title="Multi-Agent Support API")

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

@app.post("/chat")
def chat(req: ChatRequest):
    return run_agent(req.message, req.session_id)

# Run with: uvicorn api_server:app --reload --port 8000
```

### Replace Memory with Redis (high scale)

```python
# memory/redis_memory.py
import redis, json

r = redis.Redis(host="localhost", port=6379)

def get_history(session_id: str, last_n: int = 10) -> list[dict]:
    raw = r.lrange(f"session:{session_id}", -last_n * 2, -1)
    return [json.loads(m) for m in raw]

def add_turn(session_id: str, role: str, content: str) -> None:
    r.rpush(f"session:{session_id}", json.dumps({"role": role, "content": content}))
    r.expire(f"session:{session_id}", 86400)   # 24-hour TTL
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `GEMINI_API_KEY` not set or wrong | Check `utils/llm_client.py` line 17 — paste your key from https://aistudio.google.com/apikey |
| `ModuleNotFoundError: google.generativeai` | Run `pip install google-generativeai` |
| `ResourceExhausted: 429` API error | Free tier rate limit hit — wait 60 seconds or upgrade plan |
| FAISS import error | Run `pip install faiss-cpu` |
| sentence-transformers slow on first run | Normal — downloading ~90MB embedding model once |
| Knowledge base empty / no results | Run `get_knowledge_base(force_rebuild=True)` to rebuild the FAISS index |
| Empty or wrong responses | Run with `--debug` flag: `python run.py --debug` |
| Low intent confidence | Add more domain-specific documents to `SAMPLE_DOCUMENTS` in `rag/knowledge_base.py` |
| Memory not persisting between sessions | Check write permissions in the `multi_agent_support/memory/` directory |
| `ModuleNotFoundError: multi_agent_support` | Make sure you are running commands from the `multi_agent_support_project/` root directory |

---

## LLM Options Comparison

| Option | Cost | Setup | Privacy | Best for |
|--------|------|-------|---------|----------|
| **Google AI Studio** (current) | Free (1500 req/day) | 2 min — API key only | Data sent to Google | Development + moderate production |
| **OpenRouter** | Free credits | 5 min | Data sent to OpenRouter | Access to many models |
| **Ollama (local)** | Free forever | 10 min + download | 100% private | High volume + full data control |
| **Vertex AI** | Pay per token | 15 min | Google Cloud | Enterprise scale |

To switch LLM provider, only `utils/llm_client.py` needs to change. All agents are completely unaffected.

---

## Quick Start Summary

```bash
# 1. Get free API key from https://aistudio.google.com/apikey
#    Paste it into utils/llm_client.py line 17

# 2. Set up environment
cd multi_agent_support_project
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 3. Build knowledge base
python -c "from multi_agent_support.rag.knowledge_base import get_knowledge_base; get_knowledge_base(force_rebuild=True)"

# 4. Run
python run.py --debug
```

---

## License

MIT — use freely in commercial or personal projects.
