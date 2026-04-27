# GAM LangGraph

LangGraph-native General Agentic Memory (GAM) for long-term agent memory, graph
orchestration, and retrieval-based research.

This repository publishes the LangGraph adaptation only. The original procedural
GAM baseline is not included in this release, and the unpublished manuscript is
not committed. Public notes are summarized in `docs/`.

![GAM LangGraph system architecture](docs/assets/system_architecture.png)

## What It Includes

- A memorize graph that turns session content into abstracted memory pages.
- A research graph that plans retrieval, searches memory, integrates evidence,
  reflects on missing information, and optionally extracts concise answers.
- In-memory and JSON-backed stores for pages and memory abstracts.
- BM25, vector, and page-index retriever adapters.
- Lightweight RULER-style benchmark scripts and sample JSONL files.
- Public-safe architecture, research, and benchmark documentation.

## Installation

```bash
python3 -m pip install -e ".[dev]"
```

Install optional provider and retrieval dependencies when you want to run real
LLM-backed demos or benchmarks:

```bash
python3 -m pip install -e ".[retrieval,providers,benchmark]"
```

Copy `.env.example` to `.env` and add provider keys if you use cloud models.

## Quickstart

```python
from gam_langgraph import MemoryAgent, ResearchAgent
from gam_langgraph.state.stores import InMemoryMemoryStore, InMemoryPageStore
from gam_langgraph.retrievers import create_retrievers_from_pages
from gam_langgraph.config import GAMConfig

config = GAMConfig.for_benchmark()

page_store = InMemoryPageStore()
memory_store = InMemoryMemoryStore()

memory_agent = MemoryAgent(
    llm=config.get_memorize_llm().to_langchain(),
    page_store=page_store,
    memory_store=memory_store,
)

memory_agent.memorize("The user is researching graph-based agentic memory.")

retrievers = create_retrievers_from_pages(
    page_store=page_store,
    embeddings=None,
)

research_agent = ResearchAgent(
    llm=config.get_research_llm().to_langchain(),
    retrievers=retrievers,
    page_store=page_store,
    memory_store=memory_store,
)

result = research_agent.research("What is the user researching?")
print(result.integrated_memory)
```

## Benchmarks

Small sample files live in `gam_langgraph/benchmark/data/samples/`. Full RULER
datasets are intentionally excluded because they are generated, large, and easy
to recreate.

```bash
python3 gam_langgraph/benchmark/scripts/run_benchmark.py \
  --data-dir gam_langgraph/benchmark/data/samples \
  --max-samples 1 \
  --tasks niah_single_1
```

Benchmark outputs are written to `.gam_runtime/`, which is ignored by git.

## Documentation

- `docs/ARCHITECTURE.md` explains the graph design.
- `docs/RESEARCH_SUMMARY.md` summarizes the unpublished research direction.
- `docs/BENCHMARKS.md` describes benchmark reproduction and included samples.
- `docs/experiment_results.md` keeps historical result notes.

## Compatibility

The public package name is `gam_langgraph`. A small compatibility shim keeps
common `gam_langGraph` imports working during migration.

## Status

This is a research implementation. APIs may change as the LangGraph adaptation,
benchmark harness, and paper draft mature.
