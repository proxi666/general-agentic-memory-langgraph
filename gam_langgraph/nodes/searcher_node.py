"""
Searcher Node - Executes search plan by calling retrievers.

Matches original: gam/agents/research_agent.py _search()
Supports all three retriever types: keyword, vector, page_index
"""
from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import ResearchState, Hit


def searcher_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Execute search plan by calling retrievers.
    
    Uses plan.tools to decide which retrievers to call:
    - "keyword": BM25 keyword search
    - "vector": Dense semantic search
    - "page_index": Direct page fetch by ID
    
    Input state fields:
        - search_plan: The plan from planner_node
        
    Output state fields:
        - hits: List of Hit objects from all searches
    """
    retrievers = config["configurable"].get("retrievers", {})
    page_store = config["configurable"]["page_store"]
    verbose = bool(config["configurable"].get("verbose", False))
    plan = state["search_plan"]
    all_hits = []
    
    # Debug logging
    if verbose:
        print(f"\n[SEARCHER] Planned tools: {plan.tools}")
        print(f"[SEARCHER] Available retrievers: {list(retrievers.keys()) if retrievers else 'None'}")
        print(f"[SEARCHER] Keyword queries: {plan.keyword_collection}")
        print(f"[SEARCHER] Vector queries: {plan.vector_queries}")
        print(f"[SEARCHER] Page indices: {plan.page_index}")

    # Execute each planned tool
    for tool in plan.tools:
        
        # =====================
        # KEYWORD (BM25) SEARCH
        # =====================
        if tool == "keyword" and plan.keyword_collection:
            keyword_retriever = retrievers.get("keyword")
            if keyword_retriever:
                # Combine keywords into single query (matches original)
                combined_keywords = " ".join(plan.keyword_collection)
                if verbose:
                    print(f"[SEARCHER] Keyword search: '{combined_keywords}'")
                
                results = keyword_retriever.search([combined_keywords], top_k=5)
                # Flatten List[List[Hit]] to List[Hit]
                for result_list in results:
                    all_hits.extend(result_list)
                    
                if verbose:
                    print(f"[SEARCHER] Keyword hits: {len(sum(results, []))}")
            else:
                if verbose:
                    print("[SEARCHER] Keyword retriever not available")

        # =====================
        # VECTOR (DENSE) SEARCH
        # =====================
        elif tool == "vector" and plan.vector_queries:
            vector_retriever = retrievers.get("vector")
            if vector_retriever:
                if verbose:
                    print(f"[SEARCHER] Vector search: {plan.vector_queries}")
                
                results = vector_retriever.search(plan.vector_queries, top_k=5)
                # Flatten List[List[Hit]]
                for result_list in results:
                    all_hits.extend(result_list)
                    
                if verbose:
                    print(f"[SEARCHER] Vector hits: {len(sum(results, []))}")
            else:
                if verbose:
                    print("[SEARCHER] Vector retriever not available")

        # =======================
        # PAGE INDEX (DIRECT FETCH)
        # =======================
        elif tool == "page_index" and plan.page_index:
            if verbose:
                print(f"[SEARCHER] Page index fetch: {plan.page_index}")
            
            # Try using the page_index retriever adapter first
            page_index_retriever = retrievers.get("page_index")
            
            if page_index_retriever:
                # Convert indices to query string for adapter
                query = ",".join(str(idx) for idx in plan.page_index)
                results = page_index_retriever.search([query], top_k=len(plan.page_index))
                for result_list in results:
                    all_hits.extend(result_list)
                if verbose:
                    print(f"[SEARCHER] Page index hits (via adapter): {len(sum(results, []))}")
            else:
                # Fallback: direct page_store access
                for pid in plan.page_index:
                    page = page_store.get(pid)
                    if page:
                        all_hits.append(Hit(
                            page_id=str(pid),
                            snippet=page.content,
                            # Match original GAM: no special score for page_index hits.
                            score=0.0,
                            source="page_index",
                            meta={"direct_fetch": True}
                        ))
                if verbose:
                    print(f"[SEARCHER] Page index hits (direct): {len([h for h in all_hits if h.source == 'page_index'])}")
    
    # =========================================================================
    # DEDUPLICATION & RANKING (Matches GAM _search logic)
    # =========================================================================
    unique_hits = {}
    hits_without_id = []
    
    for hit in all_hits:
        if hit.page_id:
            # If page_id exists, keep the one with higher score
            existing = unique_hits.get(hit.page_id)
            if not existing or (hit.score > existing.score):
                unique_hits[hit.page_id] = hit
        else:
            hits_without_id.append(hit)
            
    # Combine and sort by score descending
    final_hits = list(unique_hits.values()) + hits_without_id
    final_hits.sort(key=lambda h: h.score if h.score is not None else 0, reverse=True)
    
    # Summary logging
    if verbose:
        print(f"[SEARCHER] Total hits found: {len(all_hits)}")
        print(f"[SEARCHER] After dedup: {len(final_hits)}")
    
    if not final_hits:
        if verbose:
            if not retrievers or all(v is None for v in retrievers.values()):
                print("[SEARCHER] WARNING: No retrievers available!")
                print("Did you forget to rebuild after memorization?")
                print("Try: rebuild_retrievers(retrievers, page_store, embeddings)")
            else:
                print("[SEARCHER] WARNING: Retrievers returned no results!")
                print("The search queries may not match any stored content.")

    # Return hits - they'll be merged with existing via reducer
    return {"hits": final_hits}
