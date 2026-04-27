"""
gam_langgraph - LangGraph native implementation of GAM (General Agentic Memory)

High-level API:
    from gam_langgraph import ResearchAgent, MemoryAgent
    from gam_langgraph.state.stores import PersistentPageStore, PersistentMemoryStore, InMemoryPageStore, InMemoryMemoryStore
"""
from gam_langgraph.agents import ResearchAgent, MemoryAgent, ResearchOutput, MemoryUpdate
from gam_langgraph.graphs import build_research_graph, build_memorize_graph
from gam_langgraph.state.stores import PersistentPageStore, PersistentMemoryStore, InMemoryPageStore, InMemoryMemoryStore

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # High-level agents
    "ResearchAgent",
    "MemoryAgent",
    "ResearchOutput",
    "MemoryUpdate",
    # Graph builders
    "build_research_graph",
    "build_memorize_graph",
    # Stores
    "PersistentPageStore",
    "PersistentMemoryStore",
    "InMemoryPageStore",
    "InMemoryMemoryStore",
]
