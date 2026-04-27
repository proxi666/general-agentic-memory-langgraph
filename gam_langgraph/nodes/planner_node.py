"""
Planner Node - Generates search plan based on query and memory.

Matches original: gam/agents/research_agent.py _planning()
"""
from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import ResearchState, SearchPlan
from gam_langgraph.prompts.planner_prompt import PLANNER_PROMPT


def planner_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Generate a search plan based on the query and available memory.

    Memory context includes page indices like original:
    "Page 0: {abstract}\nPage 1: {abstract}\n..."

    Input state fields:
        - current_query: What we're trying to answer
        - memory_abstracts: Context from memory
        - integrated_result: What we've learned so far (may be empty)
    
    Output state fields:
        - search_plan: The generated SearchPlan
    """
    # Extract dependencies from config
    llm = config["configurable"]["llm"]
    verbose = bool(config["configurable"].get("verbose", False))

    # Build memory context with page indices (matching original)
    # Original: memory_context_lines.append(f"Page {i}: {abstract}")
    # With per-sample memory (~10-20 pages), all abstracts fit in context
    memory_abstracts = state.get("memory_abstracts", [])
    
    if memory_abstracts:
        memory_lines = [
            f"Page {i}: {abstract}" 
            for i, abstract in enumerate(memory_abstracts)
        ]
        memory_context = "\n".join(memory_lines)
    else:
        memory_context = "No memory currently."

    # Build the prompt
    prompt = PLANNER_PROMPT.format(
        request=state["current_query"],
        memory=memory_context,
    )

    # Debug logging
    if verbose:
        print(f"\n[PLANNER] Query: {state['current_query']}")
        print(f"[PLANNER] Memory pages: {len(memory_abstracts)}")

    # Call LLM with structured output (matches original GAM behavior).
    try:
        structured_llm = llm.with_structured_output(SearchPlan)
        plan = structured_llm.invoke(prompt)
        if verbose:
            print(f"[PLANNER] Generated plan - tools: {plan.tools}")
    except Exception as e:
        if verbose:
            print(f"[PLANNER] Structured plan failed: {e}")
        plan = SearchPlan(
            info_needs=[],
            tools=[],
            keyword_collection=[],
            vector_queries=[],
            page_index=[],
        )

    return {"search_plan": plan}
