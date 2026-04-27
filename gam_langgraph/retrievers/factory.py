"""
Retriever Factory functions for GAM LangGraph.

Provides factory and rebuild functions for creating retrievers from page stores.
"""
from typing import List, Optional, Any, Dict
import json
import hashlib
from pathlib import Path

from gam_langgraph.retrievers.bm25_retriever import BM25RetrieverAdapter
from gam_langgraph.retrievers.dense_retriever import DenseRetrieverAdapter
from gam_langgraph.retrievers.index_retriever import IndexRetrieverAdapter


def _pages_digest(pages: List[Any]) -> str:
    """
    Compute a stable digest for a list of pages based on page_id + content.
    Used to decide whether cached indices are still valid.
    """
    h = hashlib.sha256()
    for p in pages:
        h.update(str(getattr(p, "page_id", "")).encode("utf-8"))
        h.update(getattr(p, "content", "").encode("utf-8"))
    return h.hexdigest()


def create_retrievers_from_pages(
    page_store: Any, 
    embeddings: Any = None,
    include_page_index: bool = True,
    vector_cache_dir: Optional[str] = ".gam_runtime/index/vector",
    force_rebuild: bool = False,
) -> dict:
    """
    Factory function to create all retrievers from a page store.
    
    Args:
        page_store: PersistentPageStore with loaded pages
        embeddings: LangChain embeddings model (for dense retriever)
        include_page_index: Whether to include page_index retriever
        
    Returns:
        Dict with "keyword", "vector", and optionally "page_index" retrievers
    """
    from langchain_community.retrievers import BM25Retriever
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    
    pages = page_store.load()
    
    result = {
        "keyword": None,
        "vector": None,
    }
    
    if include_page_index:
        result["page_index"] = IndexRetrieverAdapter(page_store)
    
    if not pages:
        return result
    
    # Build documents with page_id in metadata
    docs = [
        Document(
            page_content=p.content,
            metadata={"page_id": getattr(p, 'page_id', str(i))}
        )
        for i, p in enumerate(pages)
    ]
    
    # BM25 (keyword search)
    try:
        bm25 = BM25Retriever.from_documents(docs)
        result["keyword"] = BM25RetrieverAdapter(bm25)
    except Exception as e:
        print(f"Warning: Failed to create BM25 retriever: {e}")
    
    # Dense/Vector (if embeddings provided).
    # If vector_cache_dir is None, build in-memory only (no disk I/O).
    if embeddings:
        try:
            texts = [doc.page_content for doc in docs]
            metadatas = [doc.metadata for doc in docs]

            if vector_cache_dir is None:
                print(f"📊 [EMBEDDING] Creating in-memory vector index with {len(docs)} documents (batched)...")
                EMBED_BATCH_SIZE = 100
                all_embeddings = []
                for i in range(0, len(texts), EMBED_BATCH_SIZE):
                    batch_texts = texts[i:i + EMBED_BATCH_SIZE]
                    batch_embeddings = embeddings.embed_documents(batch_texts)
                    all_embeddings.extend(batch_embeddings)
                # Convert embeddings to numpy arrays for FAISS compatibility
                import numpy as np
                all_embeddings_np = [np.array(emb, dtype=np.float32) for emb in all_embeddings]
                text_embedding_pairs = list(zip(texts, all_embeddings_np))
                vectorstore = FAISS.from_embeddings(
                    text_embeddings=text_embedding_pairs,
                    embedding=embeddings,
                    metadatas=metadatas
                )
            else:
                cache_dir = Path(vector_cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
                digest_file = cache_dir / "digest.json"
                index_digest = _pages_digest(pages)

                use_cache = False
                if digest_file.exists() and not force_rebuild:
                    try:
                        with open(digest_file, "r") as f:
                            cached = json.load(f)
                        if cached.get("digest") == index_digest:
                            use_cache = True
                    except Exception:
                        use_cache = False

                if use_cache and (cache_dir / "index.faiss").exists():
                    print(f"📊 [EMBEDDING] Loading cached vector index from {cache_dir}...")
                    vectorstore = FAISS.load_local(
                        folder_path=str(cache_dir),
                        embeddings=embeddings,
                        allow_dangerous_deserialization=True
                    )
                else:
                    print(f"📊 [EMBEDDING] Creating vector index with {len(docs)} documents (batched)...")
                    EMBED_BATCH_SIZE = 100
                    all_embeddings = []
                    for i in range(0, len(texts), EMBED_BATCH_SIZE):
                        batch_texts = texts[i:i + EMBED_BATCH_SIZE]
                        batch_embeddings = embeddings.embed_documents(batch_texts)
                        all_embeddings.extend(batch_embeddings)
                        print(f"📊 [EMBEDDING] Batch {i//EMBED_BATCH_SIZE + 1}/{(len(texts)-1)//EMBED_BATCH_SIZE + 1}")

                    # Convert embeddings to numpy arrays for FAISS compatibility
                    import numpy as np
                    all_embeddings_np = [np.array(emb, dtype=np.float32) for emb in all_embeddings]
                    text_embedding_pairs = list(zip(texts, all_embeddings_np))
                    vectorstore = FAISS.from_embeddings(
                        text_embeddings=text_embedding_pairs,
                        embedding=embeddings,
                        metadatas=metadatas
                    )
                    vectorstore.save_local(str(cache_dir))
                    with open(digest_file, "w") as f:
                        json.dump({"digest": index_digest}, f)
                    print(f"✅ [EMBEDDING] Vector index created and cached at {cache_dir}")

            result["vector"] = DenseRetrieverAdapter(vectorstore, embeddings)
        except Exception as e:
            print(f"Warning: Failed to create dense retriever: {e}")
    
    return result


def rebuild_retrievers(retrievers: dict, page_store: Any, embeddings: Any = None) -> None:
    """
    Rebuild all retriever indices after memorization.
    
    Call this after adding pages to ensure search indices are up to date.
    
    Args:
        retrievers: Dict of retriever adapters
        page_store: Updated page store
        embeddings: Embeddings model (for vector retriever)
    """
    for name, retriever in retrievers.items():
        if retriever is None:
            continue
            
        try:
            if name == "vector" and embeddings:
                retriever.update(page_store, embeddings)
            else:
                retriever.update(page_store)
            print(f"✅ Rebuilt {name} retriever index")
        except Exception as e:
            print(f"❌ Failed to rebuild {name} retriever: {e}")
