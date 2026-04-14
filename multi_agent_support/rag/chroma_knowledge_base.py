"""
rag/chroma_knowledge_base.py
-----------------------------
ChromaDB alternative to the FAISS knowledge base.

Use this if you prefer ChromaDB's persistent collection management
and built-in metadata filtering over FAISS's speed.

To switch: in agents/retriever.py, replace:
    from ..rag.knowledge_base import get_knowledge_base
with:
    from ..rag.chroma_knowledge_base import get_chroma_knowledge_base as get_knowledge_base

Install ChromaDB:
    pip install chromadb

ChromaDB advantages over FAISS:
    ✓ Built-in persistence (no manual save/load)
    ✓ Metadata filtering (filter by category, source)
    ✓ Built-in embedding function support
    ✗ Slower than FAISS for large indexes
    ✗ Heavier dependency
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_store")
COLLECTION_NAME = "customer_support_kb"


class ChromaKnowledgeBase:
    """
    ChromaDB-backed semantic search knowledge base.

    Drop-in replacement for KnowledgeBase in FAISS.
    Exposes the same .search() and .add_documents() interface.
    """

    def __init__(self, persist_dir: str = CHROMA_DIR):
        try:
            import chromadb
            from chromadb.utils import embedding_functions
        except ImportError:
            raise ImportError(
                "ChromaDB not installed. Run: pip install chromadb\n"
                "Or use the default FAISS knowledge base instead."
            )

        os.makedirs(persist_dir, exist_ok=True)

        # Persistent client — data survives restarts automatically
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Use sentence-transformers for embeddings (same model as FAISS KB)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        # Get or create the collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},  # Cosine similarity
        )

        logger.info(
            f"ChromaDB initialized. Collection '{COLLECTION_NAME}' "
            f"has {self.collection.count()} documents."
        )

    def add_documents(self, documents: list[dict]) -> None:
        """
        Add documents to the ChromaDB collection.

        Args:
            documents: Same format as FAISS KB: [{"content", "source", "category"}, ...]
        """
        if not documents:
            return

        # ChromaDB requires unique string IDs for each document
        existing_count = self.collection.count()

        ids = [f"doc_{existing_count + i}" for i in range(len(documents))]
        texts = [doc["content"] for doc in documents]
        metadatas = [
            {"source": doc.get("source", ""), "category": doc.get("category", "")}
            for doc in documents
        ]

        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )

        logger.info(f"Added {len(documents)} documents to ChromaDB. Total: {self.collection.count()}")

    def search(
        self,
        query: str,
        top_k: int = 4,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Retrieve top-k most similar documents.

        Args:
            query: Natural language search query
            top_k: Number of results
            category_filter: If set, only return docs matching this category
                             (e.g., "refund", "booking") — ChromaDB advantage!

        Returns:
            List of {"content", "source", "category", "relevance_score"}
        """
        if self.collection.count() == 0:
            return []

        where = {"category": category_filter} if category_filter else None

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        for i in range(len(results["documents"][0])):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            distance = results["distances"][0][i]
            similarity = 1.0 - (distance / 2.0)

            meta = results["metadatas"][0][i]
            docs.append({
                "content": results["documents"][0][i],
                "source": meta.get("source", ""),
                "category": meta.get("category", ""),
                "relevance_score": similarity,
            })

        return docs

    def clear(self) -> None:
        """Delete and recreate the collection (for testing/reset)."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection '{COLLECTION_NAME}' cleared.")


def get_chroma_knowledge_base(force_rebuild: bool = False) -> ChromaKnowledgeBase:
    """
    Factory that returns a populated ChromaKnowledgeBase.

    If documents already exist in the ChromaDB collection, skips re-adding.
    Set force_rebuild=True to wipe and re-index everything.
    """
    from .knowledge_base import SAMPLE_DOCUMENTS  # Reuse same documents

    kb = ChromaKnowledgeBase()

    if force_rebuild:
        kb.clear()

    if kb.collection.count() == 0:
        logger.info("ChromaDB collection empty. Indexing sample documents...")
        kb.add_documents(SAMPLE_DOCUMENTS)
    else:
        logger.info(f"ChromaDB loaded with {kb.collection.count()} existing documents.")

    return kb
