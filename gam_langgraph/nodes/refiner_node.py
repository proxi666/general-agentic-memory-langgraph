from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import ResearchState

def refiner_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Prepare state for next iteration.
    Called when continuing to another iteration.
    """
    reflection = state["reflection"]

    next_query = (reflection.refined_query or state["current_query"] or "").strip()

    return {
        "current_query": next_query,
        "iteration": state["iteration"] + 1,
        "hits": [],           # Clear for fresh search!
        "search_plan": None   # Will be regenerated
    }
