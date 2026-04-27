"""
Text Chunking Utilities for GAM LangGraph.

Provides multiple chunking strategies using LangChain's text splitters:
- Hierarchical (Parent-Child) chunking for precision + context
- Semantic chunking for grouping related content
- Recursive chunking for general documents
"""
import re
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ChunkConfig:
    """Configuration for text chunking."""
    # Child chunks (for indexing/retrieval)
    child_chunk_size: int = 400
    child_chunk_overlap: int = 50
    
    # Parent chunks (for context)
    parent_chunk_size: int = 2000
    parent_chunk_overlap: int = 200
    
    # Separators (priority order)
    separators: List[str] = None
    
    def __post_init__(self):
        if self.separators is None:
            self.separators = ["\n\n", "\n", ". ", " ", ""]


def recursive_chunk(
    text: str,
    chunk_size: int = 2000,
    chunk_overlap: int = 200,
    separators: Optional[List[str]] = None
) -> List[str]:
    """
    Basic recursive chunking using LangChain's RecursiveCharacterTextSplitter.
    
    Tries to split on paragraph breaks first, then sentences, then words.
    
    Args:
        text: Text to chunk
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
        separators: Custom separators (default: paragraph → sentence → word)
        
    Returns:
        List of text chunks
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len
    )
    
    return splitter.split_text(text)


def hierarchical_chunk(
    text: str,
    config: Optional[ChunkConfig] = None
) -> Tuple[List[str], List[str]]:
    """
    Hierarchical (Parent-Child) chunking for precision + context.
    
    Creates two levels of chunks:
    - Child chunks: Small, precise chunks for indexing/retrieval
    - Parent chunks: Larger chunks for providing context
    
    Use child chunks for search, return parent chunks for context.
    
    Args:
        text: Text to chunk
        config: ChunkConfig with size parameters
        
    Returns:
        Tuple of (child_chunks, parent_chunks)
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    if config is None:
        config = ChunkConfig()
    
    # Create child splitter (small, for retrieval)
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.child_chunk_size,
        chunk_overlap=config.child_chunk_overlap,
        separators=config.separators,
        length_function=len
    )
    
    # Create parent splitter (larger, for context)
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.parent_chunk_size,
        chunk_overlap=config.parent_chunk_overlap,
        separators=config.separators,
        length_function=len
    )
    
    child_chunks = child_splitter.split_text(text)
    parent_chunks = parent_splitter.split_text(text)
    
    return child_chunks, parent_chunks


def token_aware_chunk(
    text: str,
    chunk_size: int = 2000,
    chunk_overlap: int = 200,
    model_name: str = "gpt-4"
) -> List[str]:
    """
    Token-aware chunking using tiktoken.
    
    Ensures chunks don't exceed token limits for specific models.
    
    Args:
        text: Text to chunk
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap in tokens
        model_name: Model name for tokenizer (gpt-4, gpt-3.5-turbo, etc.)
        
    Returns:
        List of text chunks
    """
    from langchain_text_splitters import TokenTextSplitter
    
    splitter = TokenTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model_name=model_name
    )
    
    return splitter.split_text(text)


def semantic_chunk(
    text: str,
    embeddings,
    breakpoint_threshold_type: str = "percentile",
    breakpoint_threshold_amount: float = 95
) -> List[str]:
    """
    Semantic chunking based on embedding similarity.
    
    Groups semantically related sentences together.
    Best for complex documents where content structure matters.
    
    Args:
        text: Text to chunk
        embeddings: LangChain embeddings instance
        breakpoint_threshold_type: "percentile" or "standard_deviation"
        breakpoint_threshold_amount: Threshold value
        
    Returns:
        List of semantically coherent chunks
    """
    try:
        from langchain_experimental.text_splitter import SemanticChunker
        
        chunker = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type=breakpoint_threshold_type,
            breakpoint_threshold_amount=breakpoint_threshold_amount
        )
        
        return chunker.split_text(text)
    except ImportError:
        print("Warning: langchain_experimental not installed, falling back to recursive")
        return recursive_chunk(text)


def chunk_text_smartly_tokens(
    text: str,
    max_tokens: int = 2048,
    encoding_name: str = "cl100k_base",
) -> List[str]:
    """
    Token-aware "smart" chunking that mirrors original GAM evaluation.

    Strategy:
    - Split by paragraphs first.
    - Keep paragraph boundaries when possible.
    - If a paragraph exceeds max_tokens, split by token windows.

    This matches the paper setting where input context is segmented into
    2,048-token pages for stream processing.
    """
    try:
        import tiktoken
        encoding = tiktoken.get_encoding(encoding_name)
    except Exception:
        # Fallback to character-based chunking with rough token≈4 chars heuristic.
        approx_chars = max_tokens * 4
        return recursive_chunk(
            text,
            chunk_size=approx_chars,
            chunk_overlap=max(0, int(approx_chars * 0.1)),
        )

    def _split_into_sentences_simple(t: str) -> List[str]:
        # Lightweight fallback to keep sentence boundaries without extra deps.
        sentences = re.split(r"(?<=[.!?])\s+", t.strip())
        return [s.strip() for s in sentences if s.strip()]

    paragraphs = re.split(r"\n\s*\n", text)
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_tokens = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        para_tokens = len(encoding.encode(para))

        # If paragraph itself is too long, flush current and split by sentences
        # (matches original GAM eval behavior).
        if para_tokens > max_tokens:
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_tokens = 0

            sentences = _split_into_sentences_simple(para)
            sent_chunk: List[str] = []
            sent_tokens = 0

            for sent in sentences:
                st = len(encoding.encode(sent))
                if st > max_tokens:
                    # Sentence too long: fall back to token windows.
                    if sent_chunk:
                        chunks.append(" ".join(sent_chunk))
                        sent_chunk = []
                        sent_tokens = 0

                    tokens = encoding.encode(sent)
                    for i in range(0, len(tokens), max_tokens):
                        chunks.append(encoding.decode(tokens[i : i + max_tokens]))
                    continue

                if sent_tokens + st > max_tokens and sent_chunk:
                    chunks.append(" ".join(sent_chunk))
                    sent_chunk = [sent]
                    sent_tokens = st
                else:
                    sent_chunk.append(sent)
                    sent_tokens += st

            if sent_chunk:
                chunks.append(" ".join(sent_chunk))
            continue

        if current_tokens + para_tokens > max_tokens and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [para]
            current_tokens = para_tokens
        else:
            current_chunk.append(para)
            current_tokens += para_tokens

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def chunk_for_ruler(
    text: str,
    task_type: str = "niah",
    config: Optional[ChunkConfig] = None,
    max_tokens: int = 2048,
    encoding_name: str = "cl100k_base",
    task_specific: bool = False,
) -> List[str]:
    """
    Task-specific chunking for RULER benchmark.
    
    Args:
        text: Long context text
        task_type: RULER task type (niah, vt, cwe, fwe, qa)
        config: Optional ChunkConfig
        max_tokens: Page size in tokens (paper uses 2048)
        encoding_name: tiktoken encoding for token counting
        task_specific: If True, use heuristic task-specific char chunking
        
    Returns:
        List of chunks optimized for the task
    """
    if config is None:
        config = ChunkConfig()

    # Default path: follow paper/original GAM eval (token pages).
    if not task_specific:
        return chunk_text_smartly_tokens(
            text,
            max_tokens=max_tokens,
            encoding_name=encoding_name,
        )
    
    # Treat any NIAH-* task as retrieval/needle-in-haystack.
    # Official RULER task names are like "niah_single_1", "niah_multivalue", etc.
    if task_type.startswith("niah") or task_type in ("niah", "niah_single", "niah_multi"):
        # Needle in Haystack: use larger chunks (closer to original GAM's ~2k-token chunks)
        # ChunkConfig sizes are in characters; approximate 2k tokens ≈ 8k chars.
        niah_chunk_size = max(8000, config.parent_chunk_size * 4)
        return recursive_chunk(
            text,
            chunk_size=niah_chunk_size,
            chunk_overlap=config.parent_chunk_overlap
        )
    
    elif task_type in ("vt", "variable_tracking"):
        # Variable Tracking: Medium chunks to keep assignments together
        return recursive_chunk(
            text,
            chunk_size=800,
            chunk_overlap=100
        )
    
    elif task_type in ("cwe", "fwe", "counting"):
        # Counting tasks: Fixed-size with overlap
        return recursive_chunk(
            text,
            chunk_size=500,
            chunk_overlap=100
        )
    
    elif task_type in ("qa", "question_answering"):
        # QA: Larger chunks for more context
        return recursive_chunk(
            text,
            chunk_size=config.parent_chunk_size,
            chunk_overlap=config.parent_chunk_overlap
        )
    
    else:
        # Default: Use parent chunk size
        return recursive_chunk(
            text,
            chunk_size=config.parent_chunk_size,
            chunk_overlap=config.parent_chunk_overlap
        )


# Convenience export
__all__ = [
    "ChunkConfig",
    "recursive_chunk",
    "hierarchical_chunk",
    "token_aware_chunk",
    "semantic_chunk",
    "chunk_text_smartly_tokens",
    "chunk_for_ruler"
]
