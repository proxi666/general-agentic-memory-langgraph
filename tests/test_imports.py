def test_lowercase_package_imports():
    import gam_langgraph

    assert gam_langgraph.__version__ == "0.1.0"
    assert hasattr(gam_langgraph, "MemoryAgent")
    assert hasattr(gam_langgraph, "ResearchAgent")


def test_camelcase_compatibility_imports():
    import gam_langGraph
    import gam_langgraph
    from gam_langGraph.state.stores import InMemoryPageStore

    assert gam_langGraph.MemoryAgent is gam_langgraph.MemoryAgent
    assert InMemoryPageStore.__name__ == "InMemoryPageStore"
