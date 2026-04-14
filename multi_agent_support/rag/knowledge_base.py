"""
rag/knowledge_base.py
---------------------
FAISS-backed vector store for the RAG Retriever Agent.

Uses sentence-transformers (all-MiniLM-L6-v2) for FREE local embeddings.
No OpenAI or paid embedding APIs required.

Architecture:
    KnowledgeBase (manages FAISS index)
        ├── embed()         → convert text → dense vector
        ├── add_documents() → index chunks into FAISS
        ├── search()        → top-k similarity retrieval
        └── persist/load    → save/restore index from disk
"""

import logging
import os
import pickle
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Path where the FAISS index and metadata are saved
INDEX_DIR = os.path.join(os.path.dirname(__file__), "index")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH = os.path.join(INDEX_DIR, "metadata.pkl")

# Embedding model — runs locally, ~90MB download on first use
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384  # Output dimensionality of all-MiniLM-L6-v2


class KnowledgeBase:
    """
    FAISS-based semantic search over a curated knowledge base.

    Each document chunk is stored with:
        - Dense vector embedding (for ANN search)
        - Original text content
        - Metadata dict (source, category, etc.)

    Example:
        kb = KnowledgeBase()
        kb.add_documents(SAMPLE_DOCUMENTS)
        results = kb.search("how do I get a refund?", top_k=3)
    """

    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        logger.info(f"Loading embedding model: {embed_model_name}")
        self.embedder = SentenceTransformer(embed_model_name)

        # FAISS Inner Product index (cosine similarity after L2-normalization)
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.documents: list[dict] = []  # Parallel list to FAISS index rows

        os.makedirs(INDEX_DIR, exist_ok=True)

    def _embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts and L2-normalize for cosine similarity.

        FAISS IndexFlatIP with normalized vectors == cosine similarity.
        """
        vectors = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vectors.astype(np.float32)

    def add_documents(self, documents: list[dict]) -> None:
        """
        Add documents to the knowledge base.

        Args:
            documents: List of dicts with keys:
                - "content" (str): The text chunk
                - "source"  (str): Origin label (e.g., "faq", "policy")
                - "category" (str): Intent category this doc serves
        """
        if not documents:
            return

        texts = [doc["content"] for doc in documents]
        vectors = self._embed(texts)

        self.index.add(vectors)
        self.documents.extend(documents)

        logger.info(f"Added {len(documents)} documents. Total: {self.index.ntotal}")

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """
        Retrieve the top-k most semantically similar documents.

        Args:
            query: Natural language search query
            top_k: Number of results to return

        Returns:
            List of dicts: {"content", "source", "category", "relevance_score"}
        """
        if self.index.ntotal == 0:
            logger.warning("Knowledge base is empty. No results returned.")
            return []

        # Embed + normalize query
        q_vector = self._embed([query])

        # Search — returns distances (cosine scores) and indices
        scores, indices = self.index.search(q_vector, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for missing results
                continue
            doc = dict(self.documents[idx])
            doc["relevance_score"] = float(score)
            results.append(doc)

        return results

    def persist(self) -> None:
        """Save FAISS index and document metadata to disk."""
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump(self.documents, f)
        logger.info(f"Knowledge base saved to {INDEX_DIR}")

    def load(self) -> bool:
        """
        Load FAISS index from disk if available.

        Returns:
            True if loaded successfully, False if not found
        """
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "rb") as f:
                self.documents = pickle.load(f)
            logger.info(f"Loaded knowledge base: {self.index.ntotal} documents")
            return True
        return False


# ── Sample Knowledge Base Documents ─────────────────────────────────────────
# In production: load from your CRM, Confluence, PDFs, etc.
SAMPLE_DOCUMENTS = [
    # ── FAQ ──────────────────────────────────────────────────────────────
    {
        "content": "Our customer support is available 24/7 via chat, email, and phone. "
                   "Email response times are within 24 hours. Phone support: 1-800-555-0100.",
        "source": "faq/contact",
        "category": "faq",
    },
    {
        "content": "To track your order, log in to your account and go to 'My Orders'. "
                   "You can also use your order confirmation email which contains a tracking link.",
        "source": "faq/tracking",
        "category": "faq",
    },
    {
        "content": "We accept Visa, Mastercard, American Express, PayPal, and Apple Pay. "
                   "All transactions are secured with 256-bit SSL encryption.",
        "source": "faq/payments",
        "category": "faq",
    },
    {
        "content": "Shipping typically takes 3-5 business days for standard delivery and "
                   "1-2 business days for express. Free shipping on orders over $50.",
        "source": "faq/shipping",
        "category": "faq",
    },
    {
        "content": "Our loyalty program rewards 1 point per dollar spent. Every 100 points "
                   "equals $5 in store credit. Points expire after 12 months of inactivity.",
        "source": "faq/loyalty",
        "category": "faq",
    },
    # ── Refund policy ─────────────────────────────────────────────────────
    {
        "content": "Refunds are processed within 5-7 business days to the original payment method. "
                   "You will receive a confirmation email once the refund is initiated.",
        "source": "policy/refund",
        "category": "refund",
    },
    {
        "content": "To request a refund, you need your order ID. Refunds are accepted within "
                   "30 days of purchase for unused items in original packaging.",
        "source": "policy/refund",
        "category": "refund",
    },
    {
        "content": "Digital products and downloadable content are non-refundable after download. "
                   "If you experience technical issues, contact support for a credit instead.",
        "source": "policy/refund-exclusions",
        "category": "refund",
    },
    {
        "content": "Partial refunds may be issued for items returned in opened but acceptable "
                   "condition. A restocking fee of 15% applies to opened electronics.",
        "source": "policy/refund-partial",
        "category": "refund",
    },
    # ── Booking ───────────────────────────────────────────────────────────
    {
        "content": "You can book installation, consultation, or maintenance services online. "
                   "Available slots are shown in real-time on the booking page.",
        "source": "booking/overview",
        "category": "booking",
    },
    {
        "content": "To reschedule a booking, cancel at least 24 hours before the appointment. "
                   "Cancellations within 24 hours incur a $25 cancellation fee.",
        "source": "booking/cancellation",
        "category": "booking",
    },
    {
        "content": "Installation service includes setup, testing, and a 60-minute user walk-through. "
                   "Available Monday–Saturday, 8am–6pm in supported zip codes.",
        "source": "booking/installation",
        "category": "booking",
    },
    {
        "content": "Maintenance service visits are 90 minutes and cover diagnostics, cleaning, "
                   "and minor adjustments. Parts are billed separately.",
        "source": "booking/maintenance",
        "category": "booking",
    },
    # ── Escalation / Human handoff ────────────────────────────────────────
    {
        "content": "Complex billing disputes, legal matters, or complaints about service quality "
                   "are handled by our senior support team. Escalation tickets are prioritized "
                   "and responded to within 4 hours during business hours.",
        "source": "support/escalation",
        "category": "escalation",
    },
    {
        "content": "For accessibility accommodations or ADA-related requests, please contact "
                   "our dedicated accessibility team at accessibility@company.com.",
        "source": "support/accessibility",
        "category": "escalation",
    },
]


def get_knowledge_base(force_rebuild: bool = False) -> KnowledgeBase:
    """
    Factory function that returns a populated KnowledgeBase.

    If a persisted index exists on disk and force_rebuild=False,
    loads from disk (fast). Otherwise, rebuilds from SAMPLE_DOCUMENTS.

    Args:
        force_rebuild: If True, always rebuild from scratch

    Returns:
        Ready-to-query KnowledgeBase instance
    """
    kb = KnowledgeBase()

    if not force_rebuild and kb.load():
        logger.info("Knowledge base loaded from disk.")
        return kb

    logger.info("Building knowledge base from sample documents...")
    kb.add_documents(SAMPLE_DOCUMENTS)
    kb.persist()
    return kb
