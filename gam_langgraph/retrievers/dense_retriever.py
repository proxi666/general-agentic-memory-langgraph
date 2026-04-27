"""
Dense (Vector) Retriever Adapter for GAM LangGraph.

Wrapper around LangChain's FAISS vector store that provides the `.search()` interface.
"""
from typing import List, Any, Dict

from gam_langgraph.state.schemas import Hit


class DenseRetrieverAdapter:
    """
    Wrapper around LangChain's FAISS vector store.
    
    Provides the `.search()` interface expected by searcher_node.
    
    Usage:
        from langchain_community.vectorstores import FAISS
        
        vectorstore = FAISS.from_texts(texts, embeddings)
        dense = DenseRetrieverAdapter(vectorstore)
        hits = dense.search(["semantic query"], top_k=5)
    """
    
    def __init__(self, vectorstore: Any, embeddings: Any = None):
        self.vectorstore = vectorstore
        self.embeddings = embeddings
    
    def search(self, queries: List[str], top_k: int = 5) -> List[List[Hit]]:
        """
        Semantic search for each query.
        
        Args:
            queries: List of natural language queries
            top_k: Number of results per query
            
        Returns:
            List of hit lists, one per query
        """
        if self.vectorstore is None:
            return [[]]

        # Match original GAM dense retriever behavior:
        # aggregate scores across multiple vector queries into a single top_k list.
        page_scores: Dict[str, float] = {}
        page_snippets: Dict[str, str] = {}

        for query in queries:
            try:
                docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=top_k)
            except Exception as e:
                print(f"Vector search failed for query '{query[:50]}...': {e}")
                continue

            for doc, distance in docs_with_scores:
                page_id = doc.metadata.get("page_id")
                if page_id is None:
                    continue
                page_id = str(page_id)
                similarity = float(1.0 / (1.0 + float(distance)))  # Convert distance to similarity
                page_scores[page_id] = page_scores.get(page_id, 0.0) + similarity
                # Keep the first snippet we see for this page.
                page_snippets.setdefault(page_id, doc.page_content)

        if not page_scores:
            return [[]]

        ranked = sorted(page_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        hits: List[Hit] = []
        for rank, (page_id, total_score) in enumerate(ranked):
            hits.append(
                Hit(
                    page_id=page_id,
                    snippet=page_snippets.get(page_id, ""),
                    score=float(total_score),
                    source="vector",
                    meta={"rank": rank, "score": float(total_score)},
                )
            )

        return [hits]
    
    def update(self, page_store: Any, embeddings: Any = None) -> None:
        """Rebuild vector index from page store with BATCHED embedding for efficiency."""
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document
        import numpy as np
        
        emb = embeddings or self.embeddings
        if not emb:
            print("Warning: No embeddings model provided for vector update")
            return
            
        pages = page_store.load()
        if not pages:
            return
            
        docs = [
            Document(
                page_content=p.content,
                metadata={"page_id": p.page_id}
            )
            for p in pages
        ]
        
        if docs:
            # OPTIMIZATION: Batch embed all texts at once instead of one-by-one
            print(f"📊 [EMBEDDING] Batching {len(docs)} documents for embedding...")
            texts = [doc.page_content for doc in docs]
            metadatas = [doc.metadata for doc in docs]
            
            # Batch embed in chunks of 100 (Nebius Cloud)
            EMBED_BATCH_SIZE = 100
            all_embeddings = []
            for i in range(0, len(texts), EMBED_BATCH_SIZE):
                batch_texts = texts[i:i + EMBED_BATCH_SIZE]
                batch_embeddings = emb.embed_documents(batch_texts)
                all_embeddings.extend(batch_embeddings)
                print(f"📊 [EMBEDDING] Embedded batch {i//EMBED_BATCH_SIZE + 1}/{(len(texts)-1)//EMBED_BATCH_SIZE + 1}")
            
            # Create FAISS index from pre-computed embeddings
            text_embedding_pairs = list(zip(texts, all_embeddings))
            self.vectorstore = FAISS.from_embeddings(
                text_embeddings=text_embedding_pairs,
                embedding=emb,
                metadatas=metadatas
            )
            self.embeddings = emb
            print(f"✅ [EMBEDDING] Vector index created with {len(docs)} documents")
