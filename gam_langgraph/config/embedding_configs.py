"""
Embedding Configuration classes for GAM LangGraph.

Provides dataclasses for configuring embedding models.
"""
from dataclasses import dataclass
from typing import Optional, List
import os


@dataclass
class NebiusEmbeddingConfig:
    """Configuration for Nebius AI Studio embedding model."""
    model_name: str = "Qwen/Qwen3-Embedding-8B"
    api_key: Optional[str] = None
    base_url: str = "https://api.studio.nebius.ai/v1/"
    batch_size: int = 100  # Process in batches to avoid API limits
    
    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("NEBIUS_API_KEY")
    
    def to_langchain(self):
        """Create custom Nebius embeddings wrapper that uses raw text input (not tokenized)."""
        from langchain_core.embeddings import Embeddings
        from openai import OpenAI
        import logging
        
        logger = logging.getLogger(__name__)
        model_name = self.model_name
        batch_size = self.batch_size
        
        class NebiusEmbeddings(Embeddings):
            """Custom Nebius embeddings that bypass LangChain's tokenization."""
            
            def __init__(self, client: OpenAI, model: str):
                self.client = client
                self.model = model

            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                """Embed documents using raw text (NOT tokenized input)."""
                if not texts:
                    return []
                    
                all_embeddings = []
                
                # Process in batches
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    
                    # Clean texts - replace newlines and limit length
                    cleaned_batch = []
                    for text in batch:
                        # Truncate very long texts to avoid API limits (8192 tokens ≈ 32000 chars)
                        cleaned = text.replace("\n", " ")[:30000]
                        cleaned_batch.append(cleaned)
                    
                    try:
                        # Direct API call with raw text (NOT tokens)
                        response = self.client.embeddings.create(
                            input=cleaned_batch,
                            model=self.model
                        )
                        batch_embeddings = [d.embedding for d in response.data]
                        all_embeddings.extend(batch_embeddings)
                    except Exception as e:
                        logger.error(f"Embedding batch {i//batch_size} failed: {e}")
                        raise
                
                return all_embeddings

            def embed_query(self, text: str) -> List[float]:
                """Embed a single query using raw text."""
                cleaned_text = text.replace("\n", " ")[:30000]
                response = self.client.embeddings.create(
                    input=[cleaned_text],
                    model=self.model
                )
                return response.data[0].embedding

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return NebiusEmbeddings(client, model_name)


@dataclass
class OllamaEmbeddingConfig:
    """Configuration for local Ollama embedding model."""
    model_name: str = "qwen3-embedding:0.6b"  # Fast, good quality
    base_url: str = "http://localhost:11434"
    batch_size: int = 32  # Optimized for RTX 3070
    
    def to_langchain(self):
        """Create custom Batched Ollama embeddings wrapper using direct API calls."""
        from langchain_core.embeddings import Embeddings
        import requests
        import logging
        
        logger = logging.getLogger(__name__)
        model_name = self.model_name
        base_url = self.base_url
        batch_size = self.batch_size

        class BatchedOllamaEmbeddings(Embeddings):
            """Fast batched embeddings for local Ollama."""
            
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                if not texts:
                    return []
                
                all_embeddings = []
                # Process in batches to leverage GPU parallelism
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    try:
                        # Direct call to Ollama's efficient /api/embed endpoint
                        response = requests.post(
                            f"{base_url}/api/embed",
                            json={"model": model_name, "input": batch},
                            timeout=60
                        )
                        response.raise_for_status()
                        batch_embeddings = response.json().get("embeddings", [])
                        all_embeddings.extend(batch_embeddings)
                    except Exception as e:
                        logger.error(f"Ollama embedding batch failed: {e}")
                        raise
                return all_embeddings

            def embed_query(self, text: str) -> List[float]:
                """Embed a single query."""
                embeddings = self.embed_documents([text])
                return embeddings[0] if embeddings else []

        return BatchedOllamaEmbeddings()
