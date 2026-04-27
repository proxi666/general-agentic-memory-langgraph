# Benchmarks

The repository includes benchmark code and tiny sample JSONL files for smoke
testing. Full generated RULER datasets, logs, indexes, and temporary repos are
excluded from git.

## Included Samples

Sample files are in `gam_langgraph/benchmark/data/samples/`:

- `niah_single_1.jsonl`
- `niah_multikey_1.jsonl`
- `vt.jsonl`

## Running A Smoke Benchmark

```bash
python3 gam_langgraph/benchmark/scripts/run_benchmark.py \
  --data-dir gam_langgraph/benchmark/data/samples \
  --tasks niah_single_1 \
  --max-samples 1
```

This requires provider credentials and model dependencies. Outputs are written
under `.gam_runtime/benchmark/results/`.

## Recreating Larger Runs

Use `gam_langgraph/benchmark/code/convert_ruler_official.py` to convert official
RULER data into the runner format. Keep generated datasets outside git or under
ignored paths.
