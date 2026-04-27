"""
Memorize Graph - Converts session content into memory pages.

Flow: generate_abstract → create_page → store_page → END

"""
from datetime import datetime
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig

from gam_langgraph.state.schemas import MemorizeState, Page
from gam_langgraph.nodes.memorizer_node import abstract_generator_node


def create_page_node(state: MemorizeState, config: RunnableConfig) -> dict:
    """
    Create a Page object from the generated abstract and session content.
    
    Matches original: MemoryAgent._decorate() logic for creating header and page.
    """
    page_store = config["configurable"]["page_store"]
    abstract = state["current_memo"]
    
    # Create header exactly like original: "[ABSTRACT] {abstract}"
    header = f"[ABSTRACT] {abstract}"
    
    # Get next page_id from page_store (thread-safe)
    next_id = page_store.get_next_id()
    
    # Create the page object
    page = Page(
        page_id=str(next_id),
        header=header,
        content=state["session_content"],
        session_id=state["session_id"],
        created_at=datetime.now().isoformat()
    )
    
    return {
        "current_header": header,
        "page": page
    }


def store_page_node(state: MemorizeState, config: RunnableConfig) -> dict:
    """
    Store the page in page_store and update retriever indices.
    
    Matches original: MemoryAgent.memorize() steps 3-4.
    """
    # 1. GET DEPENDENCIES from config (injected at runtime)
    page_store = config["configurable"]["page_store"]       # Where pages live (like a database)
    memory_store = config["configurable"].get("memory_store") # Where abstracts live (for quick lookup)
    retrievers = config["configurable"].get("retrievers", {}) # BM25, Vector search indices

    # 2. EXTRACT DATA from state
    page = state["page"]              # The Page object to store
    abstract = state["current_memo"]  # "Bug fix: NullPointerException in UserService"

    # 3. SAVE PAGE to permanent storage
    page_store.add(page)  
    # Now page_store has: [Page0, Page1, Page2, Page3 ← NEW]

    # 4. SAVE ABSTRACT to memory index
    if memory_store:
        memory_store.add(abstract)
    # Now memory_store has: ["Abstract0", "Abstract1", "Abstract2", "Bug fix: NullPointer..." ← NEW]

    # 5. UPDATE SEARCH INDICES so the new page is searchable
    for name, retriever in retrievers.items():
        if retriever is None:
            continue
        retriever.update(page_store)  
    # BM25 index now knows about "NullPointerException", "UserService", etc.
    # Vector index now has embeddings for the new page

    # 6. RETURN partial state update (merged via reducer)
    return {"memory_abstracts": [abstract]}


def build_memorize_graph(checkpointer=None):
    """
    Build the memorize graph.
    
    Args:
        checkpointer: Optional LangGraph checkpointer for persistence
        
    Returns:
        Compiled StateGraph
    """
    builder = StateGraph(MemorizeState)
    
    # Add nodes (matching original _decorate flow)
    builder.add_node("generate_abstract", abstract_generator_node)
    builder.add_node("create_page", create_page_node)
    builder.add_node("store_page", store_page_node)
    
    # Add edges
    builder.add_edge(START, "generate_abstract")
    builder.add_edge("generate_abstract", "create_page")
    builder.add_edge("create_page", "store_page")
    builder.add_edge("store_page", END)
    
    return builder.compile(checkpointer=checkpointer)
