"""
Integrator Node - Synthesizes search results into coherent knowledge.

Matches original: gam/agents/research_agent.py _integrate()

This is the complete implementation.
"""
from typing import List
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import ResearchState, Hit
from gam_langgraph.prompts.integrator_prompt import INTEGRATOR_PROMPT


# =============================================================================
# Structured Output Schema (matches original INTEGRATE_SCHEMA)
# =============================================================================

class IntegrationResult(BaseModel):
    """Structured output from integrator LLM call."""
    content: str = Field(
        default="",
        description="Integrated factual summary relevant to the question"
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Page IDs of sources that supported the facts"
    )


# =============================================================================
# Node Function (THIS WAS MISSING!)
# =============================================================================

def integrator_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Integrate search hits into a coherent knowledge summary.
    
    Matches original: research_agent._integrate()
    
    Input state fields:
        - hits: List of Hit objects from searcher_node
        - integrated_result: Previous integrated knowledge (may be empty)
        - original_query: The question we're trying to answer
        
    Output state fields:
        - integrated_result: Updated integrated knowledge
        - sources: Page IDs used in integration
    """
    llm = config["configurable"]["llm"]
    verbose = bool(config["configurable"].get("verbose", False))
    hits: List[Hit] = state.get("hits", [])
    previous_result = state.get("integrated_result", "")
    question = state.get("original_query", state.get("current_query", ""))
    
    # Debug logging
    if verbose:
        print(f"\n[INTEGRATOR] Integrating {len(hits)} hits")
        print(f"[INTEGRATOR] Previous result length: {len(previous_result)} chars")
    
    if not hits:
        return {"integrated_result": previous_result}

    # GAM uses top_k=5 per retriever, so after dedup we could have ~10-15 unique hits
    evidence_lines = []
    hit_sources = []
    
    # Process hits to generate evidence context
    for i, hit in enumerate(hits, 1):
        # Include page_id in evidence text if available (matches original)
        source_info = f"[{hit.source}]"
        if hit.page_id:
            source_info = f"[{hit.source}]({hit.page_id})"
            hit_sources.append(hit.page_id)
        
        # Use full snippet (already capped in retrievers to avoid overflow).
        evidence_lines.append(f"{i}. {source_info} {hit.snippet}")
    
    evidence_context = "\n".join(evidence_lines) if evidence_lines else "No search results"
    
    # Do not aggressively truncate evidence for RULER; original GAM passes
    # full page snippets (up to top-k hits).
    
    # Build prompt
    prompt = INTEGRATOR_PROMPT.format(
        question=question,
        evidence_context=evidence_context,
        result=previous_result or "No previous knowledge"
    )
    
    # Call LLM with structured output
    try:
        structured_llm = llm.with_structured_output(IntegrationResult)
        result = structured_llm.invoke(prompt)
        
        # ============================================
        # KEY FIX: Extract content field!
        # 
        # WRONG (what was happening):
        #   return {"integrated_result": str(result)}  
        #   # Returns "content: Scott Derrickson..."
        #
        # CORRECT:
        #   return {"integrated_result": result.content}
        #   # Returns "Scott Derrickson..."
        # ============================================
        
        integrated_content = result.content  # <-- Extract the field!
        sources = result.sources if result.sources else hit_sources
        
        if verbose:
            print(f"[INTEGRATOR] Integrated result: {len(integrated_content)} chars")
            print(f"[INTEGRATOR] Sources used: {sources[:5]}...")
        
        return {
            "integrated_result": integrated_content,
            "sources": sources
        }
        
    except Exception as e:
        if verbose:
            print(f"[INTEGRATOR] Error: {e}")
        return {"integrated_result": previous_result}
