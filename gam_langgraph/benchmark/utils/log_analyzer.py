#!/usr/bin/env python3
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

def analyze_results(results_path: Path):
    if not results_path.exists():
        print(f"Error: Results file not found at {results_path}")
        return

    with open(results_path, 'r') as f:
        data = json.load(f)

    task_type = data.get("task_type", "unknown")
    accuracy = data.get("accuracy", 0)
    correct = data.get("correct", 0)
    total = data.get("total", 0)
    avg_time = data.get("avg_time", 0)
    details = data.get("details", [])

    print("\n" + "="*80)
    print(f"📊 DETAILED ANALYSIS: {task_type.upper()}")
    print("="*80)
    print(f"Overall Accuracy:  {accuracy:.2%} ({correct}/{total})")
    print(f"Avg Time/Sample:   {avg_time:.2f}s")
    print("-" * 80)

    for i, sample in enumerate(details):
        status = "✅ PASS" if sample.get("correct") else "❌ FAIL"
        idx = sample.get("index", i)
        
        # Ground truth is often a list
        gt = sample.get("ground_truth", [])
        pred = sample.get("prediction", "N/A")
        
        # In NIAH, we care about the magic number/UUID
        print(f"[{i+1}] Index: {idx} | {status}")
        print(f"    Expected: {gt}")
        print(f"    Found:    {pred[:100]}..." if len(str(pred)) > 100 else f"    Found:    {pred}")
        
        # Iteration info if available
        history = sample.get("history", [])
        if history:
            print(f"    Retrieval Steps: {len(history)} iterations")
            for j, step in enumerate(history):
                # Searcher, Reflector, etc.
                node = step.get("node", "unknown")
                if "reflection" in step:
                    quality = step["reflection"].get("quality", "N/A")
                    print(f"      {j+1}. [{node}] Quality: {quality}")
        print("-" * 40)

    print("="*80 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Detailed Log Analyzer for GAM Benchmarks")
    parser.add_argument("results", type=Path, help="Path to a results.json file")
    args = parser.parse_args()
    analyze_results(args.results)

if __name__ == "__main__":
    main()
