"""
Checkpointing utilities for GAM LangGraph.

Provides factory functions for creating checkpointers:
- Memory checkpointer (for testing)
- SQLite checkpointer (for persistence)
"""
from langgraph.checkpoint.memory import MemorySaver


def get_memory_checkpointer():
    """
    Create an in-memory checkpointer.
    
    Use for:
    - Testing
    - Short-lived sessions
    - No persistence needed
    """
    return MemorySaver()


def get_sqlite_checkpointer(db_path: str = "checkpoints.db"):
    """
    Create a SQLite checkpointer for persistent state.
    
    Use for:
    - Production
    - Long-running conversations
    - State that should survive restarts
    
    Args:
        db_path: Path to SQLite database file
        
    Returns:
        SqliteSaver checkpointer
    """
    from langgraph.checkpoint.sqlite import SqliteSaver
    import sqlite3
    
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


# Example usage:
# 
# from gam_langgraph.utils.checkpointing import get_memory_checkpointer
# 
# checkpointer = get_memory_checkpointer()
# graph = build_research_graph(checkpointer=checkpointer)
# 
# # Run with thread_id for conversation tracking
# config = {
#     "configurable": {
#         "thread_id": "user-123-session-1",
#         "llm": my_llm,
#         "retrievers": my_retrievers,
#         "page_store": my_page_store
#     }
# }
# result = graph.invoke(initial_state, config)
