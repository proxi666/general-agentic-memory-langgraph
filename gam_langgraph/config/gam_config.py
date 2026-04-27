"""
GAMConfig - Complete configuration for GAM LangGraph.

Main configuration class with ablation study presets.
"""
from dataclasses import dataclass, field
from typing import Optional

from gam_langgraph.config.llm_configs import NebiusConfig
from gam_langgraph.config.embedding_configs import NebiusEmbeddingConfig, OllamaEmbeddingConfig
from gam_langgraph.config.retriever_configs import BM25Config, DenseRetrieverConfig


@dataclass
class GAMConfig:
    """
    Complete configuration for GAM LangGraph.
    
    Usage:
        config = GAMConfig()
        llm = config.llm.to_langchain()
        embeddings = config.embeddings.to_langchain()
    """
    # LLM (default: Nebius Qwen3-32B)
    llm: NebiusConfig = field(default_factory=NebiusConfig)
    
    # Specific LLMs for hybrid setup
    research_llm: Optional[NebiusConfig] = None
    memorize_llm: Optional[NebiusConfig] = None
    
    # Embeddings (default: Nebius Qwen3-Embedding-8B)
    embeddings: NebiusEmbeddingConfig = field(default_factory=NebiusEmbeddingConfig)
    
    # Retrievers
    bm25: BM25Config = field(default_factory=BM25Config)
    dense: DenseRetrieverConfig = field(default_factory=DenseRetrieverConfig)
    
    # Storage
    page_store_dir: str = ".gam_runtime/pages"
    memory_store_dir: str = ".gam_runtime/memory"
    checkpoint_db: str = ".gam_runtime/checkpoints.db"
    
    # Research settings
    max_iterations: int = 3
    
    # Retriever toggles for ablation study (Table 3 in paper)
    use_bm25: bool = True      # BM25 keyword search
    use_vector: bool = True    # FAISS/Dense vector search
    use_page_index: bool = True # Direct page index lookup
    
    def get_research_llm(self):
        """Get config for research LLM (falls back to default llm)."""
        return self.research_llm or self.llm
        
    def get_memorize_llm(self):
        """Get config for memorize LLM (falls back to default llm)."""
        return self.memorize_llm or self.llm
    
    @classmethod
    def for_benchmark(cls):
        """
        Optimized configuration for NIAH benchmarking:
        - Researcher: Qwen3-30B-A3B (MoE, 131K context) - Fast + large context
        - Memorizer: Llama 3.1 8B (fast, small) - Fast abstraction
        - Embeddings: Local Ollama (qwen3-embedding:0.6b) - Fast local embeddings
        """
        return cls(
            # Default fallback
            llm=NebiusConfig(model_name="Qwen/Qwen3-32B"),
            
            # Qwen3-30B MoE for research (131K context - no overflow!)
            research_llm=NebiusConfig(model_name="Qwen/Qwen3-30B-A3B-Instruct-2507"),
            memorize_llm=NebiusConfig(model_name="Qwen/Qwen3-32B"),
            
            # Embeddings: Local Ollama (qwen3-embedding:0.6b) - Fast!
            # embeddings=NebiusEmbeddingConfig()  # Cloud - commented out
            embeddings=OllamaEmbeddingConfig(model_name="qwen3-embedding:0.6b")
        )
    
    # =========================================================================
    # Ablation Study Presets (Table 3 in GAM paper)
    # =========================================================================
    
    @classmethod
    def ablation_only_page_index(cls):
        """Only Page-ID retrieval (Table 3 Row 1)."""
        config = cls.for_benchmark()
        config.use_bm25 = False
        config.use_vector = False
        config.use_page_index = True
        return config
    
    @classmethod
    def ablation_only_vector(cls):
        """Only Embedding/Dense retrieval (Table 3 Row 2)."""
        config = cls.for_benchmark()
        config.use_bm25 = False
        config.use_vector = True
        config.use_page_index = False
        return config
    
    @classmethod
    def ablation_only_bm25(cls):
        """Only BM25 keyword retrieval (Table 3 Row 3)."""
        config = cls.for_benchmark()
        config.use_bm25 = True
        config.use_vector = False
        config.use_page_index = False
        return config
    
    @classmethod
    def ablation_bm25_page_index(cls):
        """BM25 + Page-ID (Table 3 Row 4)."""
        config = cls.for_benchmark()
        config.use_bm25 = True
        config.use_vector = False
        config.use_page_index = True
        return config
    
    @classmethod
    def ablation_all_three(cls):
        """All Three (Full) - BM25 + Vector + Page-ID (Table 3 Row 5)."""
        config = cls.for_benchmark()
        config.use_bm25 = True
        config.use_vector = True
        config.use_page_index = True
        return config
