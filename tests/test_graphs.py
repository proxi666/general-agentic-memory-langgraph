from gam_langgraph.graphs import build_memorize_graph, build_research_graph


def test_graph_builders_compile():
    memorize_graph = build_memorize_graph()
    research_graph = build_research_graph()

    assert memorize_graph is not None
    assert research_graph is not None
