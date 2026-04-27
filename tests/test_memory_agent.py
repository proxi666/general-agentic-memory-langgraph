from types import SimpleNamespace

from gam_langgraph import MemoryAgent
from gam_langgraph.state.stores import InMemoryMemoryStore, InMemoryPageStore


class FakeLLM:
    def invoke(self, prompt):
        assert "INPUT_MESSAGE" in prompt or "The user prefers" in prompt
        return SimpleNamespace(content="user preference about compact summaries")


def test_memory_agent_memorize_updates_stores():
    page_store = InMemoryPageStore()
    memory_store = InMemoryMemoryStore()
    agent = MemoryAgent(
        llm=FakeLLM(),
        page_store=page_store,
        memory_store=memory_store,
    )

    result = agent.memorize("The user prefers compact summaries.")

    pages = page_store.load()
    memory = memory_store.load()

    assert result.abstract == "user preference about compact summaries"
    assert result.page_id == "0"
    assert len(pages) == 1
    assert pages[0].header == "[ABSTRACT] user preference about compact summaries"
    assert memory.abstracts == ["user preference about compact summaries"]
