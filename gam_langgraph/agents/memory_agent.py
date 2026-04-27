"""
MemoryAgent - High-level interface for the memorize graph.

Provides clean wrapper class that matches the original GAM API:
- MemoryAgent.memorize(message) -> MemoryUpdate
"""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from langchain_core.language_models import BaseChatModel

from gam_langgraph.graphs import build_memorize_graph
from gam_langgraph.state.schemas import Page
from gam_langgraph.utils.checkpointing import get_memory_checkpointer


@dataclass
class MemoryUpdate:
    """Output from MemoryAgent.memorize()"""
    new_page: Page          # The created page
    abstract: str           # The generated abstract
    page_id: str            # ID of the new page


class MemoryAgent:
    """
    High-level interface for the memorize graph.
    
    Matches original: gam/agents/memory_agent.py
    
    Usage:
        agent = MemoryAgent(llm, page_store, memory_store)
        result = agent.memorize("User discussed GAM architecture...")
        print(result.abstract)
    """
    
    def __init__(
        self,
        llm: BaseChatModel,
        page_store: Any,
        memory_store: Optional[Any] = None,
        retrievers: Optional[Dict[str, Any]] = None,
        checkpointer: Optional[Any] = None,
        verbose: bool = False,
    ):
        self.llm = llm
        self.page_store = page_store
        self.memory_store = memory_store
        self.retrievers = retrievers or {}
        self.verbose = verbose
        
        # Build graph with optional checkpointer
        self.checkpointer = checkpointer or get_memory_checkpointer()
        self.graph = build_memorize_graph(checkpointer=self.checkpointer)
    
    def memorize(
        self,
        message: str,
        session_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        memorizer_prompt_addon: Optional[str] = None,  # Benchmark-specific addon
        task_type: Optional[str] = None,               # Task type (e.g., 'vt')
        verbose: Optional[bool] = None,
    ) -> MemoryUpdate:
        """
        Store a message as a memory page.
        
        Args:
            message: The content to memorize
            session_id: Optional session identifier
            thread_id: Optional thread ID for checkpointing
            system_prompt: Task-specific instructions (e.g., "A special magic number is hidden...")
            memorizer_prompt_addon: Benchmark-specific instructions appended to system prompt
            
        Returns:
            MemoryUpdate with created page and abstract
        """
        use_verbose = self.verbose if verbose is None else bool(verbose)
        # Load existing abstracts for context
        if self.memory_store:
            state = self.memory_store.load()
            existing_abstracts = getattr(state, 'abstracts', [])
        else:
            existing_abstracts = []
        
        # Build initial state
        initial_state = {
            "session_id": session_id or f"session-{id(self)}",
            "session_content": message.strip(),
            "memory_abstracts": existing_abstracts,
            "current_memo": None,
            "current_header": None,
            "page": None
        }
        
        # Build config (include system_prompt and memorizer_prompt_addon for memorizer_node)
        config = {
            "configurable": {
                "thread_id": thread_id or f"memorize-{id(self)}",
                "llm": self.llm,
                "page_store": self.page_store,
                "memory_store": self.memory_store,
                "retrievers": self.retrievers,
                "verbose": use_verbose,
                "system_prompt": system_prompt or "",  # Pass to memorizer_node
                "memorizer_prompt_addon": memorizer_prompt_addon or "",  # Benchmark addon
                "task_type": task_type or ""           # Task category
            }
        }
        
        # Run graph
        result = self.graph.invoke(initial_state, config)
        
        page = result.get("page")
        
        return MemoryUpdate(
            new_page=page,
            abstract=result.get("current_memo", ""),
            page_id=page.page_id if page else ""
        )
