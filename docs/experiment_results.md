# RULER Benchmark Experiment Results

## Status Note (Post-Cleanup)

This file includes historical runs that were produced before the recent cleanup that removed benchmark-facing heuristics. The following shortcuts are now removed from the codebase and should be considered when interpreting older numbers:

- Planner numeric keyword injection
- Anti-premature-stop reflection continuation
- Regex-based fallback abstracts in the memorizer
- Global hit cap in the integrator

If you want post-cleanup numbers, re-run the benchmarks and append them here as a new section.

## Model Configuration

### Current Models (Nebius AI Studio)

| Component | Model | Notes |
|-----------|-------|-------|
| **Researcher LLM** | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Planning, reflection, integration |
| **Memorizer LLM** | `Qwen/Qwen2.5-Coder-7B-fast` | Abstract generation ⚠️ |
| **Embeddings** | `Qwen/Qwen3-Embedding-8B` | Vector search |

---

## VT (Variable Tracking) Experiments

### Summary Table

| Run | n | Strict Accuracy (all-5) | Official VT Score (0-100) | Memorizer | Researcher | Log File | Notes |
|-----|---|-------------------------|--------------------------|-----------|------------|----------|-------|
| Pilot | 5 | 80% | (not recorded) | Qwen2.5-Coder-7B | Qwen3-30B-A3B | `benchmark_vt_pilot.log` | Historical; VT-specific hacks were present |
| Debug | 10 | 70% | (not recorded) | Qwen2.5-Coder-7B | Qwen3-30B-A3B | `benchmark_vt_debug.log` | Historical; regex checks were present |
| Paper-faithful v1 | 10 | 50% | (not recorded) | Qwen2.5-Coder-7B | Qwen3-30B-A3B | `benchmark_vt_v2.log` | Historical; first cleanup pass |
| Paper-faithful v2 | 10 | 60% | (not recorded) | Qwen2.5-Coder-7B | Qwen3-30B-A3B | `benchmark_vt_n10.log` | Historical; minor prompt changes |
| Keyword Fix | 10 | 70% | 94.0 | Qwen2.5-Coder-7B | Qwen3-30B-A3B | `benchmark_vt_n10.log` | Historical; included numeric keyword injection + fallback abstracts |
| Keyword Fix | 50 | 70% | 85.2 | Qwen2.5-Coder-7B | Qwen3-30B-A3B | `benchmark_vt_n50.log` | Historical; included numeric keyword injection + fallback abstracts |

### Key Finding: Memorizer Limitation (Historical)

During the n=50 run, we observed that **355 out of ~3250 chunks (~11%)** triggered the "Low-signal abstract" fallback. The memorizer was generating abstracts like:

```
"The grass is green. The sky is blue. The sun is yellow..."
```

This is the **haystack noise**, not the variable assignments! The memorizer (`Qwen2.5-Coder-7B`) is optimized for code generation, not summarization.

**Root cause:** VT chunks are 99% haystack noise + 1% VAR assignment. The model summarizes the majority content (noise) instead of structured data.

Note: This observation was logged when the low-signal fallback was still enabled. That fallback has been removed, so memorizer failures now surface directly in abstracts rather than being post-corrected.

---

## NIAH (Needle In A Haystack) Experiments

| Task | n | Accuracy | Log File | Notes |
|------|---|----------|----------|-------|
| **NIAH-1** | 100 | **100%** ✅ | `benchmark_niah_1.log` | Single needle - Perfect! |
| NIAH-2 | 100 | 50% | `benchmark_niah_2.log` | Multi-hop reasoning |
| NIAH-3 | 100 | 68% | `benchmark_niah_3.log` | UUID matching |
| **NIAH-MK1** | 100 | **93%** ✅ | `benchmark_niah_mk1.log` | Multi-key - Excellent! |

---

## Results Directory Structure

```
results/
├── ruler_final/          # Full benchmark runs
├── ruler_vt_n50/         # VT n=50 with keyword fix
├── ruler_vt_keyword_fix/ # VT n=10 with keyword fix
├── ruler_vt_n10_v2/      # Paper-faithful v2
├── ruler_vt_debug/       # Debug runs
└── ablation/             # Retriever ablation studies
```

---

## GAM Paper Baseline (Target)

| Task | Paper Metric | Paper Result | Our Best | Notes |
|------|-------------|-------------|----------|-------|
| VT/MT | Official RULER score (`string_match_all`) | >90 | **94.0** (n=10) / 85.2 (n=50) | Paper’s “>90%” is likely the official MT score, not strict all-5 EM |
| NIAH-1 | >95% | **100%** ✅ | +5% |
| NIAH-2 | >90% | 50% | -40% |
| NIAH-3 | >90% | 68% | -22% |
| NIAH-MK1 | >90% | **93%** ✅ | +3% |

---

## Removed Heuristics (Current Code)

The following benchmark-facing shortcuts were removed to match original GAM behavior more closely:

1. **Numeric keyword injection** (`planner_node.py`)
2. **Anti-premature-stop continuation** (`reflector_node.py`)
3. **Regex fallback abstracts** (`memorizer_node.py`)
4. **Global hit cap** (`integrator_node.py`)

---

## Next Steps

1. [ ] Upgrade memorizer to `Qwen2.5-32B-Instruct`
2. [ ] Re-run VT n=50 with better memorizer
3. [ ] Run full n=100 for all tasks
4. [ ] Compare against GAM paper baselines
