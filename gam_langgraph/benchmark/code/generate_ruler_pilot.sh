#!/bin/bash
# Generate RULER datasets for pilot test (10 samples each)
# All tasks use 128K context (131072 tokens)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BENCHMARK_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RULER_SYNTHETIC="$BENCHMARK_ROOT/RULER/scripts/data/synthetic"
OUTPUT_DIR="$BENCHMARK_ROOT/data/ruler_pilot"

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "RULER Dataset Generation - Pilot (10 samples each)"
echo "=========================================="
echo "Output: $OUTPUT_DIR"
echo ""

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate rag

cd "$BENCHMARK_ROOT/RULER/scripts/data"

# Common args - use OpenAI tiktoken (works offline, no HF download needed)
TOKENIZER="cl100k_base"
TOKENIZER_TYPE="openai"
MAX_SEQ=131072
TOKENS_GEN=50
# Selected core tasks for RAG performance evaluation.
# NIAH Single 1 and NIAH Multikey 1 provide the most critical metrics
# for single-point and multi-point retrieval in long contexts.
NUM_SAMPLES=10

echo "[1/3] Generating NIAH Single 1 (10 samples)..."
python prepare.py \
    --save_dir "$OUTPUT_DIR" \
    --benchmark "synthetic" \
    --task "niah_single_1" \
    --tokenizer_path "$TOKENIZER" \
    --tokenizer_type "$TOKENIZER_TYPE" \
    --max_seq_length $MAX_SEQ \
    --num_samples $NUM_SAMPLES

echo "[2/3] Generating NIAH Multikey 1 (10 samples)..."
python prepare.py \
    --save_dir "$OUTPUT_DIR" \
    --benchmark "synthetic" \
    --task "niah_multikey_1" \
    --tokenizer_path "$TOKENIZER" \
    --tokenizer_type "$TOKENIZER_TYPE" \
    --max_seq_length $MAX_SEQ \
    --num_samples $NUM_SAMPLES

echo "[3/3] Generating VT (10 samples)..."
python prepare.py \
    --save_dir "$OUTPUT_DIR" \
    --benchmark "synthetic" \
    --task "vt" \
    --tokenizer_path "$TOKENIZER" \
    --tokenizer_type "$TOKENIZER_TYPE" \
    --max_seq_length $MAX_SEQ \
    --num_samples $NUM_SAMPLES

echo ""
echo "=========================================="
echo "Generation Complete!"
echo "=========================================="
echo "Files created in: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
