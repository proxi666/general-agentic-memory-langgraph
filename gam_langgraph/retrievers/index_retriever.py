"""
Index (Page-ID) Retriever Adapter for GAM LangGraph.

Direct page access by index, bypassing search.
"""
from typing import List, Any

from gam_langgraph.state.schemas import Hit


class IndexRetrieverAdapter:
    """
    Direct page access by index.
    
    Matches original: gam/retriever/index_retriever.py
    
    Used when the planner knows specific page IDs to fetch directly,
    bypassing search. This is useful for:
    - Following up on previously found pages
    - Accessing pages referenced in memory abstracts
    
    Usage:
        adapter = IndexRetrieverAdapter(page_store)
        hits = adapter.search(["0,1,2"], top_k=10)  # Fetch pages 0, 1, 2
    """
    
    def __init__(self, page_store: Any):
        self.page_store = page_store
    
    def search(self, queries: List[str], top_k: int = 10) -> List[List[Hit]]:
        """
        Fetch pages by index.
        
        Args:
            queries: List of comma-separated page indices (e.g., ["0,1,2"])
            top_k: Maximum pages to return (for consistency, usually ignored)
            
        Returns:
            List of hits for directly fetched pages
        """
        all_results = []
        
        for query in queries:
            hits = []
            
            # Parse indices from query string
            try:
                indices = [
                    int(idx.strip()) 
                    for idx in str(query).split(',') 
                    if idx.strip().isdigit()
                ]
            except (ValueError, AttributeError):
                indices = []
            
            # Fetch each page
            for idx in indices[:top_k]:
                page = self.page_store.get(idx)
                if page:
                    hits.append(Hit(
                        page_id=str(idx),
                        snippet=page.content,
                        # Match original GAM: page_index hits carry no score
                        # and should not dominate ranked retrieval.
                        score=0.0,
                        source="page_index",
                        meta={"direct_fetch": True}
                    ))
            
            all_results.append(hits)
        
        return all_results
    
    def update(self, page_store: Any) -> None:
        """Update reference to page store (no index to rebuild)."""
        self.page_store = page_store
