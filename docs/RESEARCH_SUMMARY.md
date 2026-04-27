# Research Summary

This repository contains a public-safe summary of unpublished work on General
Agentic Memory (GAM) adapted to LangGraph.

## Motivation

Long-running agents need more than a flat transcript. GAM stores compact memory
abstracts alongside full pages, then uses planning and retrieval to reconstruct
relevant context when answering later questions.

## LangGraph Adaptation

The LangGraph version makes each stage explicit:

- memory formation is a graph, not a monolithic method;
- research is an iterative graph with planning, retrieval, integration, and
  reflection nodes;
- state reducers preserve useful cross-node artifacts such as source page IDs;
- checkpointing can be added without changing the public agent API.

## Public Release Note

The full paper draft is intentionally not included because it is unpublished.
This repo includes code, architecture notes, sample benchmarks, and historical
experiment notes that are safe to share publicly.
