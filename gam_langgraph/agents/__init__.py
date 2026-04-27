"""
High-Level API for GAM LangGraph.

Provides clean wrapper classes that match the original GAM API:
- ResearchAgent.research(query) -> ResearchOutput
- MemoryAgent.memorize(message) -> MemoryUpdate
"""
from gam_langgraph.agents.research_agent import ResearchAgent, ResearchOutput
from gam_langgraph.agents.memory_agent import MemoryAgent, MemoryUpdate

__all__ = [
    "ResearchAgent",
    "ResearchOutput",
    "MemoryAgent",
    "MemoryUpdate",
]
