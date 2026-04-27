# GAM LangGraph

LangGraph-native **General Agentic Memory (GAM)** for long-running agents that need to
store, retrieve, and reason over accumulated context.

GAM LangGraph turns agent memory into an explicit graph system. It separates raw
conversation or document content from compact memory abstracts, then uses retrieval,
planning, integration, and reflection to answer later questions from stored memory.

This repository publishes the LangGraph adaptation only. The original procedural GAM
baseline and the unpublished manuscript are not included in this public release. Public
architecture notes, benchmark notes, and research summaries live in `docs/`.

![GAM LangGraph system architecture](docs/assets/system_architecture.png)

## Why This Exists

Most agent memory systems either keep a growing transcript, store isolated vector chunks,
or rely on manually curated notes. Those approaches become brittle when an agent has to
remember many sessions, connect older facts to newer questions, and explain which stored
pages support an answer.

GAM LangGraph experiments with a more structured memory loop:

- store each session chunk as a full memory page;
- generate a compact abstract for fast planning context;
- search full pages with keyword, vector, and direct page-index retrieval;
- integrate retrieved evidence into a coherent working memory;
- reflect on whether the answer is complete before stopping;
- preserve graph state and source IDs for debugging and reproducibility.

## What It Does

GAM LangGraph provides two high-level agents:

- `MemoryAgent`: converts new content into a memory abstract and stores a page.
- `ResearchAgent`: answers a question by planning retrieval, searching memory, integrating evidence, reflecting on missing information, and optionally extracting a concise final answer.

Under the hood, those agents are compiled LangGraph workflows:

```text
MemorizeGraph:
  generate_abstract -> create_page -> store_page

ResearchGraph:
  planner -> searcher -> integrator -> reflector
       ^                                |
       |                                v
       +----------- refiner <----- continue?

  when complete -> answer_extractor -> END
```

## Core Features

- LangGraph-based memory and research graphs.
- In-memory and JSON-backed persistent stores.
- Page schema with `page_id`, abstract header, raw content, session ID, and timestamp.
- Retriever adapters for BM25 keyword search, FAISS/vector search, and direct page-index lookup.
- Source tracking so research outputs can report which pages contributed evidence.
- Optional answer extraction for benchmark-friendly concise answers.
- Config objects for Nebius, Ollama embeddings, DeepSeek, and retrieval settings.
- RULER-style benchmark runner with small public sample files.
- Compatibility shim for older `gam_langGraph` imports while the public package standardizes on `gam_langgraph`.

## Repository Layout

```text
gam_langgraph/
  agents/       High-level MemoryAgent and ResearchAgent wrappers
  graphs/       LangGraph graph builders
  nodes/        Planner, searcher, integrator, reflector, memorizer, extractor nodes
  state/        Pydantic models, TypedDict graph state, reducers, stores
  retrievers/   BM25, vector, and page-index retriever adapters
  config/       LLM, embedding, retriever, and benchmark configuration
  benchmark/    Lightweight benchmark runner, metrics, prompts, and sample data

docs/           Architecture, research summary, benchmark notes, and diagrams
examples/       Minimal runnable examples
tests/          Offline tests using fake LLMs
```

## Installation

For local development and tests:

```bash
python3 -m pip install -e ".[dev]"
```

For retrieval and model provider support:

```bash
python3 -m pip install -e ".[retrieval,providers]"
```

For benchmark utilities:

```bash
python3 -m pip install -e ".[retrieval,providers,benchmark]"
```

If your environment cannot install scripts globally, use:

```bash
python3 -m pip install --user -e ".[dev]"
```

## Environment Setup

Copy the example environment file and fill in only the providers you plan to use:

```bash
cp .env.example .env
```

Common options:

```bash
NEBIUS_API_KEY=...
DEEPSEEK_API_KEY=...
OPENAI_API_KEY=...
OLLAMA_BASE_URL=http://localhost:11434
```

The default benchmark config uses Nebius for LLMs and Ollama for local embeddings. You
can change those defaults in `gam_langgraph/config/gam_config.py`.

## Quickstart

This example uses the configured providers, so set the needed environment variables first.

```python
from gam_langgraph import MemoryAgent, ResearchAgent
from gam_langgraph.config import GAMConfig
from gam_langgraph.retrievers import create_retrievers_from_pages
from gam_langgraph.state.stores import InMemoryMemoryStore, InMemoryPageStore

config = GAMConfig.for_benchmark()

page_store = InMemoryPageStore()
memory_store = InMemoryMemoryStore()

memory_agent = MemoryAgent(
    llm=config.get_memorize_llm().to_langchain(),
    page_store=page_store,
    memory_store=memory_store,
)

memory_agent.memorize(
    "The user is researching graph-based agentic memory for long-context agents."
)
memory_agent.memorize(
    "The implementation stores compact abstracts and full pages, then retrieves pages during research."
)

retrievers = create_retrievers_from_pages(
    page_store=page_store,
    embeddings=None,  # pass config.embeddings.to_langchain() for vector search
)

research_agent = ResearchAgent(
    llm=config.get_research_llm().to_langchain(),
    retrievers=retrievers,
    page_store=page_store,
    memory_store=memory_store,
)

result = research_agent.research("What is the user researching?")

print(result.integrated_memory)
print(result.sources)
```

## Offline Smoke Example

The example below uses a fake LLM and does not call any external model:

```bash
python3 examples/basic_usage.py
```

It is useful for checking that the package imports and the memory graph wrapper work.

## Benchmarks

Small sample files live in `gam_langgraph/benchmark/data/samples/`. Full RULER datasets,
logs, temporary repos, vector indexes, and generated outputs are intentionally excluded
from git.

Run a small benchmark smoke test after installing provider dependencies and setting keys:

```bash
python3 gam_langgraph/benchmark/scripts/run_benchmark.py \
  --data-dir gam_langgraph/benchmark/data/samples \
  --max-samples 1 \
  --tasks niah_single_1
```

Benchmark outputs are written to `.gam_runtime/`, which is ignored by git.

Historical result notes are kept in `docs/experiment_results.md`. Treat them as research
notes, not final paper claims.

## Runtime Data

Runtime state defaults to `.gam_runtime/`:

- persistent pages;
- memory abstracts;
- checkpoints;
- vector indexes;
- benchmark outputs.

This keeps generated files out of the package and out of git history.

## Testing

The test suite is offline and uses fake LLMs where needed:

```bash
python3 -m pytest -q
python3 -m compileall gam_langgraph tests
```

Current coverage checks:

- lowercase package import;
- `gam_langGraph` compatibility import;
- memory graph wrapper storing a page and abstract;
- persistent store round trip;
- graph builder compilation;
- direct page-index retrieval.

## Documentation

- `docs/ARCHITECTURE.md`: graph design and state flow.
- `docs/RESEARCH_SUMMARY.md`: public-safe summary of the unpublished research direction.
- `docs/BENCHMARKS.md`: sample benchmark data and reproduction notes.
- `docs/experiment_results.md`: historical benchmark notes.

## Compatibility

Use the lowercase package name in new code:

```python
import gam_langgraph
```

Older imports such as `gam_langGraph` are supported through a compatibility shim, but the
lowercase package is the public API going forward.

## Project Status

This is a research implementation. The architecture, prompts, benchmark harness, and APIs
may evolve as the LangGraph adaptation matures.

The paper draft is unpublished and intentionally not committed to this repository. The
public release contains code, diagrams, lightweight benchmark samples, and shareable
research notes only.

## License

MIT License. This repository is a LangGraph adaptation of General Agentic Memory and keeps
the upstream MIT attribution in `LICENSE`.
