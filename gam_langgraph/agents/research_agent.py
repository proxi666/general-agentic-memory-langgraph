"""
ResearchAgent - High-level interface for the research graph.

Provides clean wrapper class that matches the original GAM API:
- ResearchAgent.research(query) -> ResearchOutput
"""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from langchain_core.language_models import BaseChatModel

from gam_langgraph.graphs import build_research_graph
from gam_langgraph.utils.checkpointing import get_memory_checkpointer


@dataclass
class ResearchOutput:
    """Output from ResearchAgent.research()"""
    integrated_memory: str  # The full synthesized summary
    extracted_answer: str   # Concise answer for benchmarking (from answer_extractor)
    sources: List[str]      # Page IDs used
    iterations: int         # How many iterations were run
    raw: Dict[str, Any]     # Full state for debugging


class ResearchAgent:
    """
    High-level interface for the research graph.
    
    Matches original: gam/agents/research_agent.py
    
    Usage:
        agent = ResearchAgent(llm, retrievers, page_store, memory_store)
        result = agent.research("What is GAM?")
        print(result.integrated_memory)
    """
    
    def __init__(
        self,
        llm: BaseChatModel,
        retrievers: Dict[str, Any],
        page_store: Any,
        memory_store: Optional[Any] = None,
        checkpointer: Optional[Any] = None,
        max_iterations: int = 3,
        llm_memorizer: Optional[BaseChatModel] = None,  # 8B model for answer extraction
        embeddings: Optional[Any] = None,  # For retriever rebuilds (vector)
        verbose: bool = False,
    ):
        self.llm = llm
        self.llm_memorizer = llm_memorizer  # For answer_extractor node
        self.retrievers = retrievers
        self.page_store = page_store
        self.memory_store = memory_store
        self.max_iterations = max_iterations
        self.embeddings = embeddings
        self.verbose = verbose
        self._last_page_count = len(page_store.load()) if hasattr(page_store, "load") else None
        
        # Build graph with optional checkpointer
        self.checkpointer = checkpointer or get_memory_checkpointer()
        self.graph = build_research_graph(checkpointer=self.checkpointer)
    
    def research(
        self,
        query: str,
        thread_id: Optional[str] = None,
        memory_abstracts: Optional[List[str]] = None,
        ablation_config: Optional[Dict[str, bool]] = None,
        task_type: Optional[str] = None,
        disable_answer_extractor: bool = False,
        verbose: Optional[bool] = None,
    ) -> ResearchOutput:
        """
        Research a query using the memory system.
        
        Args:
            query: The question to research
            thread_id: Optional session ID for checkpointing
            memory_abstracts: Optional pre-loaded memory context
            ablation_config: Optional dict with use_bm25, use_vector, use_page_index flags
            
        Returns:
            ResearchOutput with integrated answer and metadata
        """
        use_verbose = self.verbose if verbose is None else bool(verbose)
        # Load memory abstracts if not provided
        if memory_abstracts is None:
            if self.memory_store:
                state = self.memory_store.load()
                memory_abstracts = getattr(state, 'abstracts', [])
            else:
                memory_abstracts = []
        
        # Build initial state
        initial_state = {
            "task_type": task_type,
            "original_query": query,
            "current_query": query,
            "max_iterations": self.max_iterations,
            "iteration": 0,
            "search_plan": None,
            "hits": [],
            "integrated_result": "",
            "reflection": None,
            "sources": [],  # Track page IDs used
            "memory_abstracts": memory_abstracts,
            "messages": []
        }
        
        # Build config (with ablation settings for searcher_node)
        config = {
            "recursion_limit": 50,  # Allow for deep research loops (planner->searcher->integrator->reflector->refiner)
            "configurable": {
                "thread_id": thread_id or f"research-{id(self)}",
                "llm": self.llm,
                "llm_memorizer": self.llm_memorizer,  # 8B for answer extraction
                "retrievers": self.retrievers,
                "page_store": self.page_store,
                "disable_answer_extractor": disable_answer_extractor,
                "verbose": use_verbose,
                "ablation_config": ablation_config or {
                    "use_bm25": True,
                    "use_vector": True,
                    "use_page_index": True
                }
            }
        }
        
        # Ensure retrievers are up to date (align with original _update_retrievers)
        self._update_retrievers()

        # Run graph
        result = self.graph.invoke(initial_state, config)
        
        # Extract sources from state (populated by integrator_node)
        sources = result.get("sources", [])
        
        return ResearchOutput(
            integrated_memory=result.get("integrated_result", ""),
            extracted_answer=result.get("extracted_answer", ""),
            sources=sources,
            iterations=result.get("iteration", 0) + 1,
            raw=dict(result)
        )

    def _update_retrievers(self):
        """
        Align with original GAM behavior: rebuild retrievers when page count changes.
        Uses cached retrievers if page count unchanged.
        """
        if not self.retrievers or not hasattr(self.page_store, "load"):
            return

        current_page_count = len(self.page_store.load())
        if self._last_page_count is not None and current_page_count == self._last_page_count:
            return

        try:
            from gam_langgraph.retrievers import rebuild_retrievers

            rebuild_retrievers(self.retrievers, self.page_store, embeddings=self.embeddings)
            if self.verbose:
                print(f"✅ [RESEARCH] Retrievers rebuilt (pages: {self._last_page_count} -> {current_page_count})")
        except Exception as e:
            if self.verbose:
                print(f"⚠️  [RESEARCH] Failed to rebuild retrievers: {e}")

        self._last_page_count = current_page_count
