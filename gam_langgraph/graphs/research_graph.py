"""
Research Graph - The main iterative research loop.

Flow: planner → searcher → integrator → reflector → [refiner → planner...] or END
"""
from langgraph.graph import StateGraph, START, END

from gam_langgraph.state.schemas import ResearchState
from gam_langgraph.nodes.planner_node import planner_node
from gam_langgraph.nodes.searcher_node import searcher_node
from gam_langgraph.nodes.integrator_node import integrator_node
from gam_langgraph.nodes.reflector_node import reflector_node
from gam_langgraph.nodes.refiner_node import refiner_node
from gam_langgraph.nodes.answer_extractor_node import answer_extractor_node


def should_continue(state: ResearchState) -> str:
    """
    Routing function - decides whether to continue or end.
    
    Returns:
        "end" - if enough info OR max iterations reached → end
        "continue" - if more research needed
    """
    reflection = state.get("reflection")
    
    # If reflection says we have enough info, end
    if reflection and reflection.enough:
        return "end"
    
    # Match original GAM: for step in range(max_iters) (i.e., allow max_iters total cycles).
    max_iters = state.get("max_iterations", 3)
    try:
        max_iters = int(max_iters)
    except Exception:
        max_iters = 3
    max_iters = max(1, max_iters)

    # If we've hit the last allowed iteration index, end.
    # iteration starts at 0, so last allowed is max_iters - 1.
    if state.get("iteration", 0) >= (max_iters - 1):
        return "end"
    
    # Otherwise, continue refining
    return "continue"


def build_research_graph(checkpointer=None):
    """
    Build the research graph.
    
    Args:
        checkpointer: Optional LangGraph checkpointer for persistence
        
    Returns:
        Compiled StateGraph
    """
    # 1. Create builder with state schema
    builder = StateGraph(ResearchState)

    # 2. Add all nodes
    builder.add_node("planner", planner_node)
    builder.add_node("searcher", searcher_node)
    builder.add_node("integrator", integrator_node)
    builder.add_node("reflector", reflector_node)
    builder.add_node("refiner", refiner_node)
    builder.add_node("answer_extractor", answer_extractor_node)

    # 3. Add sequential edges
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "searcher")
    builder.add_edge("searcher", "integrator")
    builder.add_edge("integrator", "reflector")

    # 4. Add conditional edge (the loop!)
    builder.add_conditional_edges(
        "reflector",  # After reflection...
        should_continue,  # Call this function
        {
            "end": "answer_extractor",      # If done → extract a concise answer
            "continue": "refiner"           # If more needed → refine and loop
        }
    )

    # 5. Refiner loops back to planner
    builder.add_edge("refiner", "planner")

    # 6. Final answer extraction is optional at runtime via config.
    builder.add_edge("answer_extractor", END)
    
    # 7. Compile graph
    return builder.compile(checkpointer=checkpointer)
