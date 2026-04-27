"""
Configuration classes for GAM LangGraph.

Provides dataclasses for configuring LLMs, embeddings, and retrievers.
Matches original: gam/config/
"""
from gam_langgraph.config.env_loader import load_env
from gam_langgraph.config.llm_configs import NebiusConfig, DeepSeekConfig
from gam_langgraph.config.embedding_configs import NebiusEmbeddingConfig, OllamaEmbeddingConfig
from gam_langgraph.config.retriever_configs import BM25Config, DenseRetrieverConfig
from gam_langgraph.config.gam_config import GAMConfig

# Load .env on import
load_env()

__all__ = [
    # Environment
    "load_env",
    # LLM Configs
    "NebiusConfig",
    "DeepSeekConfig",
    # Embedding Configs
    "NebiusEmbeddingConfig",
    "OllamaEmbeddingConfig",
    # Retriever Configs
    "BM25Config",
    "DenseRetrieverConfig",
    # Main Config
    "GAMConfig",
]
