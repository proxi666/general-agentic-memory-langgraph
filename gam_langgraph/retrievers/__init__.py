"""
LangChain-native retrievers for GAM LangGraph.

Provides adapters that match the expected interface (returns List[List[Hit]]).
Includes all three retriever types from original GAM:
- keyword (BM25)
- vector (Dense/FAISS)
- page_index (Direct page fetch)
"""
from gam_langgraph.retrievers.bm25_retriever import BM25RetrieverAdapter
from gam_langgraph.retrievers.dense_retriever import DenseRetrieverAdapter
from gam_langgraph.retrievers.index_retriever import IndexRetrieverAdapter
from gam_langgraph.retrievers.factory import (
    create_retrievers_from_pages,
    rebuild_retrievers,
)

__all__ = [
    # Retriever Adapters
    "BM25RetrieverAdapter",
    "DenseRetrieverAdapter",
    "IndexRetrieverAdapter",
    # Factory functions
    "create_retrievers_from_pages",
    "rebuild_retrievers",
]
