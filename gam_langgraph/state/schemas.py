"""
GAM LangGraph State Schemas

Key features:
1. 'sources' field with merge_sources reducer for tracking page IDs
2. merge_hits sorts by score (matching original GAM)
3. Type hints for IDE support
"""
from typing import Optional, List, Annotated, TypedDict, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

# ============================================================================
# Pydantic Data Models 
# ============================================================================

class Hit(BaseModel):
    """A single search result from any retriever."""
    page_id: str
    snippet: str  # Changed from 'content' to match original GAM
    score: float = 0.0
    source: str = "unknown"  # keyword/vector/page_index
    meta: Dict[str, Any] = Field(default_factory=dict)


class Page(BaseModel):
    """A page stored in the page store."""
    page_id: str
    header: str
    content: str
    session_id: str
    created_at: str


class SearchPlan(BaseModel):
    """
    Output of the planner node.
    Field names match original GAM: gam/schemas/__init__.py
    """
    info_needs: List[str] = Field(
        default_factory=list,
        description="Specific sub-questions to answer the main query"
    )
    tools: List[str] = Field(
        default_factory=list,
        description="Which retrievers to use: 'keyword', 'vector', 'page_index'"
    )
    keyword_collection: List[str] = Field(
        default_factory=list,
        description="Short keyword queries for BM25 retriever"
    )
    vector_queries: List[str] = Field(
        default_factory=list,
        description="Natural language queries for dense retriever"
    )
    page_index: List[int] = Field(
        default_factory=list,
        description="Specific page indices to fetch directly"
    )


class ReflectionResult(BaseModel):
    """Output of the reflector node."""
    enough: bool = Field(
        description="True if we have enough info to answer"
    )
    reasoning: str = Field(
        default="",
        description="Why we should continue or stop"
    )
    missing_info: List[str] = Field(
        default_factory=list,
        description="What's still missing (if not enough)"
    )
    refined_query: Optional[str] = Field(
        default=None,
        description="Refined query for next iteration"
    )


# ============================================================================
# Custom Reducers
# ============================================================================

def merge_hits(existing: List[Hit], new: List[Hit]) -> List[Hit]:
    """
    Merge search hits, avoiding duplicates by page_id.
    Keeps the hit with highest score if duplicate found.
    Sorts by score descending (matching original GAM).
    """
    if existing is None:
        existing = []
    if new is None:
        new = []
    
    seen: Dict[str, Hit] = {}
    hits_without_id: List[Hit] = []
    
    for hit in existing + new:
        if hit.page_id:
            if hit.page_id not in seen:
                seen[hit.page_id] = hit
            else:
                # Keep the one with higher score (matching original)
                if hit.score > seen[hit.page_id].score:
                    seen[hit.page_id] = hit
        else:
            # Hits without page_id are kept separately
            hits_without_id.append(hit)
    
    # Combine and sort by score descending (matching original)
    all_hits = list(seen.values()) + hits_without_id
    return sorted(all_hits, key=lambda h: h.score, reverse=True)


def append_unique_abstracts(existing: List[str], new: List[str]) -> List[str]:
    """
    Append new abstracts, avoiding exact duplicates.
    Matches original: InMemoryMemoryStore.add() behavior
    """
    if existing is None:
        existing = []
    if new is None:
        new = []
        
    seen = set(existing)
    result = list(existing)
    for item in new:
        if item and item not in seen:
            result.append(item)
            seen.add(item)
    return result


def merge_sources(existing: List[str], new: List[str]) -> List[str]:
    """
    Merge source lists (page IDs), preserving order but removing duplicates.
    Tracks which pages contributed to integrated results.
    """
    if existing is None:
        existing = []
    if new is None:
        new = []
        
    seen = set(existing)
    result = list(existing)
    for item in new:
        if item and item not in seen:
            result.append(item)
            seen.add(item)
    return result


# ============================================================================
# LangGraph State TypedDicts
# ============================================================================

class ResearchState(TypedDict):
    """
    State for the Research graph.
    Maps to original: ResearchAgent.research() local variables
    """
    # Optional: task identifier (e.g. "vt", "cwe") for task-specific routing.
    task_type: Optional[str]
    # Input (set once at start)
    original_query: str
    max_iterations: int

    # Dynamic (changes each iteration)
    current_query: str
    iteration: int
    search_plan: Optional[SearchPlan]
    hits: List[Hit]
    integrated_result: str
    reflection: Optional[ReflectionResult]
    
    # Track which pages were used (matching original Result.sources)
    sources: Annotated[List[str], merge_sources]

    # Context (loaded from memory)
    memory_abstracts: List[str]

    # Optional: for debugging/LangSmith tracing
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Answer extraction (novel contribution for benchmark F1)
    extracted_answer: Optional[str]
    extraction_confidence: Optional[float]


class MemorizeState(TypedDict):
    """
    State for the Memorize graph.
    Maps to original: MemoryAgent.memorize() and ._decorate()
    """
    # Input: Unique identifier for this session/document
    session_id: str 
    # Input: The raw text content to be memorized
    session_content: str
    # Context: Existing memory abstracts (used as context for generating new ones)
    memory_abstracts: Annotated[List[str], append_unique_abstracts]
    # Generated by abstract_generator_node: A concise summary of the session
    current_memo: Optional[str]
    # Generated by create_page_node: The formatted header "[ABSTRACT] {memo}"
    current_header: Optional[str]
    # Generated by create_page_node: The full Page object ready for storage
    page: Optional[Page]


# ============================================================================
# Backwards Compatibility Exports
# ============================================================================

__all__ = [
    "Hit",
    "Page", 
    "SearchPlan",
    "ReflectionResult",
    "ResearchState",
    "MemorizeState",
    "merge_hits",
    "append_unique_abstracts",
    "merge_sources",
]
