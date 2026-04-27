"""
BM25 Retriever Adapter for GAM LangGraph.

Wrapper around LangChain's BM25Retriever that provides the `.search()` interface.
"""
from typing import List, Any

from gam_langgraph.state.schemas import Hit


class BM25RetrieverAdapter:
    """
    Wrapper around LangChain's BM25Retriever.
    
    Provides the `.search()` interface expected by searcher_node.
    
    Usage:
        from langchain_community.retrievers import BM25Retriever
        
        lc_retriever = BM25Retriever.from_texts(texts)
        bm25 = BM25RetrieverAdapter(lc_retriever)
        hits = bm25.search(["query"], top_k=5)
    """
    
    def __init__(self, langchain_retriever: Any):
        self.retriever = langchain_retriever
    
    def search(self, queries: List[str], top_k: int = 5) -> List[List[Hit]]:
        """
        Search for each query and return hits.
        
        Args:
            queries: List of search queries
            top_k: Number of results per query
            
        Returns:
            List of hit lists, one per query
        """
        self.retriever.k = top_k
        all_results: List[List[Hit]] = []

        for query in queries:
            # LangChain's BM25Retriever doesn't expose scores in Document.metadata.
            # Compute BM25Okapi scores directly to match original GAM behavior.
            try:
                tokenized_query = self.retriever.preprocess_func(query)
                scores = self.retriever.vectorizer.get_scores(tokenized_query)

                scored = sorted(
                    enumerate(scores),
                    key=lambda x: float(x[1]),
                    reverse=True,
                )[:top_k]

                hits: List[Hit] = []
                for rank, (doc_idx, score) in enumerate(scored):
                    doc = self.retriever.docs[doc_idx]
                    hits.append(
                        Hit(
                            page_id=doc.metadata.get("page_id", str(doc_idx)),
                            snippet=doc.page_content,
                            score=float(score),
                            source="keyword",
                            meta={"rank": rank, "score": float(score)},
                        )
                    )
                all_results.append(hits)
                continue
            except Exception:
                # Fallback: no scores available, keep rank-based ordering.
                docs = self.retriever.invoke(query)
                hits = [
                    Hit(
                        page_id=doc.metadata.get("page_id", str(i)),
                        snippet=doc.page_content,
                        score=float(top_k - i),
                        source="keyword",
                        meta={"rank": i, "score": float(top_k - i)},
                    )
                    for i, doc in enumerate(docs[:top_k])
                ]
                all_results.append(hits)

        return all_results
    
    def update(self, page_store: Any) -> None:
        """Rebuild index from page store."""
        from langchain_community.retrievers import BM25Retriever
        from langchain_core.documents import Document
        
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
            self.retriever = BM25Retriever.from_documents(docs)
