"""Minimal in-memory example that does not call an external model."""

from types import SimpleNamespace

from gam_langgraph import MemoryAgent
from gam_langgraph.state.stores import InMemoryMemoryStore, InMemoryPageStore


class DemoLLM:
    def invoke(self, prompt):
        return SimpleNamespace(content="demo abstract about agentic memory")


def main():
    page_store = InMemoryPageStore()
    memory_store = InMemoryMemoryStore()
    agent = MemoryAgent(llm=DemoLLM(), page_store=page_store, memory_store=memory_store)

    result = agent.memorize("This project stores agent memory as searchable pages.")
    print(result.abstract)
    print(page_store.load()[0].content)


if __name__ == "__main__":
    main()
