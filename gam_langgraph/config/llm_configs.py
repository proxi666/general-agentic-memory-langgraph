"""
LLM Configuration classes for GAM LangGraph.

Provides dataclasses for configuring LLM providers.
"""
from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class NebiusConfig:
    """Configuration for Nebius AI Studio API."""
    model_name: str = "Qwen/Qwen3-32B"  # Best for benchmarking
    api_key: Optional[str] = None  # Reads from NEBIUS_API_KEY env
    temperature: float = 0.0
    max_tokens: int = 4096  # Increased for long benchmark responses
    max_retries: int = 6
    timeout: Optional[float] = None
    
    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("NEBIUS_API_KEY")
    
    def to_langchain(self):
        """Create LangChain ChatNebius client."""
        from langchain_nebius import ChatNebius
        return ChatNebius(
            model=self.model_name,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            max_retries=self.max_retries,
            timeout=self.timeout,
        )


@dataclass
class DeepSeekConfig:
    """Configuration for DeepSeek API (128K context)."""
    model_name: str = "deepseek-chat"  # DeepSeek V3
    api_key: Optional[str] = None  # Reads from DEEPSEEK_API_KEY env
    temperature: float = 0.0
    max_tokens: int = 8192
    
    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("DEEPSEEK_API_KEY")
    
    def to_langchain(self):
        """Create LangChain ChatDeepSeek client."""
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(
            model=self.model_name,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
