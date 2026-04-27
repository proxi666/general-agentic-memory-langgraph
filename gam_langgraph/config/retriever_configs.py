"""
Retriever Configuration classes for GAM LangGraph.

Simple dataclass configs for BM25 and Dense retrievers.
"""
from dataclasses import dataclass


@dataclass
class BM25Config:
    """Configuration for BM25 keyword retriever."""
    index_dir: str = ".gam_runtime/index/bm25"
    top_k: int = 5


@dataclass 
class DenseRetrieverConfig:
    """Configuration for dense (vector) retriever."""
    index_dir: str = ".gam_runtime/index/dense"
    embedding_model: str = "qwen3-embedding:0.6b"
    top_k: int = 5
