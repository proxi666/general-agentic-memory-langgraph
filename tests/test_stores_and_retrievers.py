from gam_langgraph.retrievers.index_retriever import IndexRetrieverAdapter
from gam_langgraph.state.schemas import Page
from gam_langgraph.state.stores import (
    InMemoryPageStore,
    PersistentMemoryStore,
    PersistentPageStore,
)


def make_page(page_id="0", content="stored content"):
    return Page(
        page_id=page_id,
        header="[ABSTRACT] sample",
        content=content,
        session_id="test-session",
        created_at="2026-04-27T00:00:00",
    )


def test_persistent_store_round_trip(tmp_path):
    pages_dir = tmp_path / "pages"
    memory_dir = tmp_path / "memory"

    page_store = PersistentPageStore(str(pages_dir))
    memory_store = PersistentMemoryStore(str(memory_dir))

    page_store.add(make_page(content="round trip page"))
    memory_store.add("round trip abstract")

    reloaded_pages = PersistentPageStore(str(pages_dir))
    reloaded_memory = PersistentMemoryStore(str(memory_dir))

    assert reloaded_pages.load()[0].content == "round trip page"
    assert reloaded_memory.load().abstracts == ["round trip abstract"]


def test_page_index_retriever_fetches_pages():
    page_store = InMemoryPageStore()
    page_store.add(make_page(content="needle lives here"))

    retriever = IndexRetrieverAdapter(page_store)
    results = retriever.search(["0"], top_k=1)

    assert len(results) == 1
    assert results[0][0].page_id == "0"
    assert results[0][0].snippet == "needle lives here"
    assert results[0][0].source == "page_index"
