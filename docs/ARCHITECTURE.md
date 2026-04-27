# Architecture

GAM LangGraph converts the original procedural memory loop into explicit
LangGraph state machines.

## Memorize Graph

`generate_abstract -> create_page -> store_page`

- `generate_abstract` uses the configured LLM to summarize a session chunk in
  the context of previous memory abstracts.
- `create_page` wraps the abstract and raw content into a `Page`.
- `store_page` persists the page, stores the abstract, and updates retriever
  adapters when they are provided.

## Research Graph

`planner -> searcher -> integrator -> reflector -> answer_extractor`

The reflector can route back through `refiner -> planner` until it has enough
information or the iteration limit is reached. The answer extractor is optional
at runtime and can be disabled for paper-faithful runs.

## State

Graph state is typed in `gam_langgraph.state.schemas`. Pages and memory
abstracts are stored separately so planning can use compact abstract context
while retrievers operate on full page content.

## Runtime Data

Persistent stores, vector indexes, and benchmark outputs default to
`.gam_runtime/`. That keeps generated data out of the Python package and out of
git history.
