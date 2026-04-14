"""
setup.py
--------
Allows the package to be installed in editable mode:
    pip install -e .

After that, imports work from anywhere on the system:
    from multi_agent_support.graph import run_agent
    from multi_agent_support.memory.memory_store import get_memory
"""

from setuptools import setup, find_packages

setup(
    name="multi_agent_support",
    version="1.0.0",
    description="Production Multi-Agent Customer Support System using LangGraph + gemma 4 + FAISS",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "langgraph>=0.2.0",
        "langchain-core>=0.2.0",
        "faiss-cpu>=1.7.4",
        "sentence-transformers>=2.7.0",
        "requests>=2.31.0",
        "numpy>=1.24.0",
        "typing-extensions>=4.9.0",
    ],
    extras_require={
        "chroma": ["chromadb>=0.4.0"],
        "dev": ["pytest>=7.4.0", "pytest-asyncio>=0.23.0"],
    },
)
