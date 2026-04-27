#!/usr/bin/env python3
"""
RULER Benchmark Runner for GAM LangGraph.

RULER (Rule-based Understanding of Long-context Evaluation Resource)
tests long-context processing with tasks like:
- NIAH (Needle In A Haystack)
- VT (Variable Tracking)

This suite focuses on the core Retrieval-Augmented Generation (RAG) benchmarks:
1. NIAH Single 1: Evaluates single-needle retrieval accuracy in massive contexts.
2. NIAH Multikey 1: Evaluates complex retrieval across multiple identifiers.

Usage:
  python gam_langgraph/benchmark/scripts/run_benchmark.py \\
      --data-dir gam_langgraph/benchmark/data/samples \\
      --max-samples 10 \\
      --tasks niah_single_1 niah_multikey_1
"""
import os
import sys
import random

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, project_root)

import argparse
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

from gam_langgraph import ResearchAgent, MemoryAgent
from gam_langgraph.config import GAMConfig
from gam_langgraph.state.stores import (
    PersistentPageStore,
    PersistentMemoryStore,
    InMemoryPageStore,
    InMemoryMemoryStore,
)
from gam_langgraph.retrievers import create_retrievers_from_pages
from gam_langgraph.utils.chunking import chunk_for_ruler, ChunkConfig
from gam_langgraph.benchmark.utils.metrics import (
    evaluate_answer_ruler,
    compute_accuracy,
    compute_ruler_official_score,
)

# Import benchmark-specific prompt addons (optional, fails gracefully if not present)
try:
    from gam_langgraph.benchmark.prompts.benchmark_prompts import get_memorizer_addon
except ImportError:
    def get_memorizer_addon(task_name: str) -> str:
        return ""

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

TASKS_DEFAULT = [
    "niah_single_1",
    "niah_multikey_1",
    "vt",
]

CATEGORY_MAP = {
    "Single Needle": ["niah_single_1"],
    "Multi-Key Retrieval": ["niah_multikey_1"],
    "Variable Tracking": ["vt"],
}

# Note: System prompts previously prepended to context have been removed.
# The addon prompt in benchmark_prompts.py now handles all task-specific instructions.


@dataclass
class RulerConfig:
    """Configuration for RULER benchmark."""
    data_path: str = "gam_langgraph/benchmark/data/samples/niah_single_1.jsonl"
    task_type: str = "niah_single_1"
    max_samples: Optional[int] = None
    save_results: bool = True
    results_dir: str = ".gam_runtime/benchmark/results/ruler"
    chunk_config: ChunkConfig = field(default_factory=ChunkConfig)
    chunk_tokens: int = 2048
    encoding_name: str = "cl100k_base"
    task_specific_chunking: bool = False
    max_iterations: int = 3
    memorize_batch_size: int = 1
    use_persistent_stores: bool = False
    stores_root: str = ".gam_runtime/benchmark/stores"
    verbose: bool = True
    start_sample: int = 0
    seed: Optional[int] = None  # Seed for shuffling samples


# =============================================================================
# RulerBenchmark Class
# =============================================================================

class RulerBenchmark:
    """RULER Benchmark runner for GAM LangGraph."""
    
    def __init__(self, config: RulerConfig, gam_config: Optional[GAMConfig] = None):
        self.config = config
        self.gam_config = gam_config or GAMConfig.for_benchmark()
        self.predictions: List[str] = []
        self.ground_truths: List[List[str]] = []
        self.timings: List[float] = []
        self.results: Dict[str, Any] = {}
        Path(config.results_dir).mkdir(parents=True, exist_ok=True)
    
    def load_data(self) -> List[Dict[str, Any]]:
        """Load RULER JSONL data."""
        data = []
        with open(self.config.data_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    outputs = item.get("outputs", None) or item.get("answers", [])
                    data.append({
                        "index": idx,
                        "task_type": item.get("task_type", self.config.task_type),
                        "context": item.get("context", ""),
                        "example": item.get("example", ""),
                        "instruction": item.get("instruction", ""),
                        "question": item.get("question", ""),
                        "outputs": outputs,
                    })
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON line {idx}: {e}")
        return data
    

    
    def extract_question(self, sample: Dict[str, Any]) -> str:
        """Extract question from sample."""
        example = sample.get("example", "")
        question = sample.get("question", "")
        if example and question:
            return f"{example}\n\n{question}"
        return question or ""
    
    def extract_ground_truth(self, sample: Dict[str, Any]) -> List[str]:
        """Extract ground truth answers."""
        outputs = sample.get("outputs", [])
        if isinstance(outputs, list):
            return [str(o) for o in outputs if o]
        return [str(outputs)] if outputs else []
    
    def process_sample(
        self, sample: Dict[str, Any], memory_agent: MemoryAgent,
        research_agent: ResearchAgent, page_store, memory_store, embeddings
    ) -> Dict[str, Any]:
        """Process a single RULER sample."""
        start_time = time.time()
        task_type = sample.get("task_type") or self.config.task_type

        # 1. Get context (no system prompt prepending - addon handles instructions)
        context = sample.get("context", "")
        
        # 2. Chunk context
        chunks = chunk_for_ruler(
            context, task_type=task_type, config=self.config.chunk_config,
            max_tokens=self.config.chunk_tokens, encoding_name=self.config.encoding_name,
            task_specific=self.config.task_specific_chunking,
        )
        if self.config.verbose:
            logger.info(f"  Chunked into {len(chunks)} pieces")
        
        # 3. Memorize each chunk
        memorizer_addon = get_memorizer_addon(task_type)
        question = self.extract_question(sample)
        if memorizer_addon and self.config.verbose:
            logger.info(f"  📝 Using benchmark-specific memorizer addon for task: {task_type}")
        
        session_id = f"ruler-{sample.get('index', 0)}"
        if self.config.memorize_batch_size > 1:
            with ThreadPoolExecutor(max_workers=self.config.memorize_batch_size) as executor:
                futures = {
                    executor.submit(
                        memory_agent.memorize, chunk, session_id=session_id,
                        thread_id=f"{session_id}-chunk-{i}",
                        system_prompt=question,  # Pass the query/target value here
                        memorizer_prompt_addon=memorizer_addon,
                        task_type=task_type,
                        verbose=self.config.verbose,
                    ): i for i, chunk in enumerate(chunks)
                }
                for future in as_completed(futures):
                    future.result()
        else:
            for i, chunk in enumerate(chunks):
                memory_agent.memorize(
                    chunk, session_id=session_id, thread_id=f"{session_id}-chunk-{i}",
                    system_prompt=question,  # Pass the query/target value here
                    memorizer_prompt_addon=memorizer_addon, 
                    task_type=task_type,
                    verbose=self.config.verbose,
                )
                if self.config.verbose and (i + 1) % 10 == 0:
                    logger.info(f"    Memorized {i + 1}/{len(chunks)} chunks")
        
        memorize_time = time.time() - start_time
        
        # 4. Build retrievers
        retriever_start = time.time()
        retrievers = create_retrievers_from_pages(
            page_store=page_store,
            embeddings=embeddings if self.gam_config.use_vector else None,
            include_page_index=self.gam_config.use_page_index,
            vector_cache_dir=None if not self.config.use_persistent_stores else ".gam_runtime/index/vector",
        )
        if not self.gam_config.use_bm25:
            retrievers["keyword"] = None
        
        research_agent.retrievers = retrievers
        research_agent._last_page_count = len(page_store.load())
        retriever_time = time.time() - retriever_start
        
        # 5. Research
        research_start = time.time()
        question = self.extract_question(sample)
        ablation_config = {
            "use_bm25": self.gam_config.use_bm25,
            "use_vector": self.gam_config.use_vector,
            "use_page_index": self.gam_config.use_page_index
        }
        # For VT tasks, enable answer extractor to format output as comma-separated variable names
        disable_extractor = True if task_type != "vt" else False
        result = research_agent.research(
            question, ablation_config=ablation_config,
            disable_answer_extractor=disable_extractor, task_type=task_type, verbose=self.config.verbose,
        )
        
        research_time = time.time() - research_start
        total_time = time.time() - start_time
        
        # Profile output
        if self.config.verbose:
            logger.info(f"⏱️ Memorize: {memorize_time:.1f}s | Retriever: {retriever_time:.1f}s | Research: {research_time:.1f}s | Total: {total_time:.1f}s")
        
        # For VT tasks, prefer extracted_answer (comma-separated format)
        if self.config.verbose:
            logger.info(f"  [DEBUG] task_type='{task_type}', extracted_answer='{result.extracted_answer[:100] if result.extracted_answer else 'EMPTY'}'")
        if task_type == "vt" and result.extracted_answer:
            prediction = result.extracted_answer
        else:
            prediction = result.integrated_memory or result.extracted_answer
        return {
            "prediction": prediction,
            "integrated_memory": result.integrated_memory,
            "memorize_time": memorize_time,
            "retriever_time": retriever_time,
            "research_time": research_time,
            "total_time": total_time,
            "n_chunks": len(chunks),
            "n_pages": len(page_store.load())
        }
    
    def run(self) -> Dict[str, Any]:
        """Run the RULER benchmark."""
        logger.info(f"Loading RULER data from {self.config.data_path}")
        data = self.load_data()
        
        if self.config.max_samples:
            data = data[:self.config.max_samples]
        
        # Shuffle with seed if provided
        if self.config.seed is not None:
            logger.info(f"🎲 Shuffling samples with seed={self.config.seed}")
            random.seed(self.config.seed)
            random.shuffle(data)
        logger.info(f"Running {len(data)} samples, task: {self.config.task_type}")
        
        if self.config.start_sample > 0:
            data = data[self.config.start_sample:]
        
        research_llm = self.gam_config.get_research_llm().to_langchain()
        memorize_llm = self.gam_config.get_memorize_llm().to_langchain()
        embeddings = self.gam_config.embeddings.to_langchain() if self.gam_config.use_vector else None
        
        all_results = []
        
        for idx, sample in enumerate(data):
            logger.info(f"\n[{idx + 1}/{len(data)}] Processing sample...")
            
            page_store = InMemoryPageStore()
            memory_store = InMemoryMemoryStore()
            
            memory_agent = MemoryAgent(llm=memorize_llm, page_store=page_store, memory_store=memory_store)
            research_agent = ResearchAgent(
                llm=research_llm, llm_memorizer=memorize_llm, retrievers={},
                page_store=page_store, memory_store=memory_store,
                max_iterations=self.config.max_iterations, embeddings=embeddings,
            )
            
            try:
                result = self.process_sample(sample, memory_agent, research_agent, page_store, memory_store, embeddings)
                ground_truth = self.extract_ground_truth(sample)
                is_correct = evaluate_answer_ruler(result["prediction"], ground_truth)
                
                self.predictions.append(result["prediction"])
                self.ground_truths.append(ground_truth)
                self.timings.append(result["total_time"])
                
                result["ground_truth"] = ground_truth
                result["correct"] = is_correct
                all_results.append(result)
                
                if self.config.verbose:
                    logger.info(f"  Prediction: {result['prediction'][:100]}...")
                    logger.info(f"  Ground Truth: {ground_truth}")
                    logger.info(f"  Correct: {is_correct}")
                    logger.info(f"  Time: {result['total_time']:.1f}s")
            except Exception as e:
                logger.error(f"  Error: {e}")
                self.predictions.append("")
                self.ground_truths.append(self.extract_ground_truth(sample))
                all_results.append({"error": str(e)})
            finally:
                page_store.clear()
                memory_store.clear()
        
        # Compute metrics
        self.results = compute_accuracy(self.predictions, self.ground_truths, use_ruler_eval=True)
        self.results["ruler_score"] = compute_ruler_official_score(
            self.predictions, self.ground_truths, task_type=self.config.task_type
        )
        self.results["avg_time"] = sum(self.timings) / len(self.timings) if self.timings else 0
        mem_times = [r.get("memorize_time") for r in all_results if isinstance(r, dict) and "memorize_time" in r]
        res_times = [r.get("research_time") for r in all_results if isinstance(r, dict) and "research_time" in r]
        self.results["avg_memorize_time"] = sum(mem_times) / len(mem_times) if mem_times else 0
        self.results["avg_research_time"] = sum(res_times) / len(res_times) if res_times else 0
        self.results["task_type"] = self.config.task_type
        self.results["n_samples"] = len(data)
        self.results["details"] = all_results
        
        if self.config.save_results:
            output_path = Path(self.config.results_dir) / f"{self.config.task_type}_results.json"
            with open(output_path, 'w') as f:
                json.dump(self.results, f, indent=2)
            logger.info(f"Results saved to {output_path}")
        
        logger.info(f"\n{'='*50}")
        logger.info(f"RULER Benchmark Results - {self.config.task_type}")
        logger.info(f"{'='*50}")
        logger.info(f"Accuracy: {self.results['accuracy']:.2%}")
        logger.info(f"Correct: {self.results['correct']}/{self.results['total']}")
        logger.info(f"Avg Time: {self.results['avg_time']:.1f}s/sample")
        logger.info(f"Avg Memorize: {self.results['avg_memorize_time']:.1f}s/sample")
        logger.info(f"Avg Research: {self.results['avg_research_time']:.1f}s/sample")
        
        return self.results


# =============================================================================
# CLI Entry Point
# =============================================================================

def pick_gam_config() -> GAMConfig:
    """Pick configuration for benchmark."""
    logging.info("🚀 Using Cloud Config (Nebius) for benchmark")
    return GAMConfig.for_benchmark()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    
    ap = argparse.ArgumentParser(description="Run GAM LangGraph on official RULER tasks")
    ap.add_argument("--data-dir", type=Path, default=Path("gam_langgraph/benchmark/data/samples"))
    ap.add_argument("--tasks", nargs="*", default=TASKS_DEFAULT)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--chunk-tokens", type=int, default=2048)
    ap.add_argument("--task-specific-chunking", action="store_true")
    ap.add_argument("--results-dir", type=Path, default=Path(".gam_runtime/benchmark/results/ruler_official"))
    ap.add_argument("--use-persistent-stores", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--memorize-batch-size", type=int, default=1)
    ap.add_argument("--start-sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="Seed for shuffling samples")
    args = ap.parse_args()

    gam_config = pick_gam_config()
    all_task_results: List[Dict[str, Any]] = []

    for task in args.tasks:
        task_file = args.data_dir / f"{task}.jsonl"
        if not task_file.exists():
            logging.warning(f"Skipping {task}: no file at {task_file}")
            continue

        logging.info(f"\n{'='*60}")
        logging.info(f"🏃 Running RULER task: {task}")
        logging.info(f"{'='*60}")

        ruler_cfg = RulerConfig(
            data_path=str(task_file), task_type=task, max_samples=args.max_samples,
            results_dir=str(args.results_dir / task), verbose=not args.quiet,
            max_iterations=args.max_iters, chunk_tokens=args.chunk_tokens,
            task_specific_chunking=args.task_specific_chunking,
            use_persistent_stores=args.use_persistent_stores,
            memorize_batch_size=args.memorize_batch_size, start_sample=args.start_sample,
            seed=args.seed,
        )

        bench = RulerBenchmark(config=ruler_cfg, gam_config=gam_config)
        t0 = time.time()
        res = bench.run()
        wall = time.time() - t0

        all_task_results.append({
            "task": task, "accuracy": float(res.get("accuracy", 0.0)),
            "ruler_score": float(res.get("ruler_score", 0.0)),
            "avg_time": float(res.get("avg_time", 0.0)),
            "n_samples": int(res.get("total", 0)), "wall_time": wall,
        })

    if not all_task_results:
        logging.error("No tasks ran. Check --data-dir and file names.")
        return

    def avg_for(tasks: List[str], key: str) -> float:
        vals = [r[key] for r in all_task_results if r["task"] in tasks]
        return sum(vals) / len(vals) if vals else 0.0

    overall_acc = sum(r["accuracy"] for r in all_task_results) / len(all_task_results)
    overall_time = sum(r["avg_time"] for r in all_task_results) / len(all_task_results)
    overall_ruler_score = sum(r["ruler_score"] for r in all_task_results) / len(all_task_results)

    print("\n" + "=" * 70)
    print("📏 RULER Official Benchmark Summary (GAM LangGraph)")
    print("=" * 70)
    for cat, tasks in CATEGORY_MAP.items():
        cat_acc = avg_for(tasks, "accuracy")
        cat_score = avg_for(tasks, "ruler_score")
        cat_time = avg_for(tasks, "avg_time")
        print(f"{cat:15s}  Acc: {cat_acc:.2%}  Score: {cat_score:.2f}  AvgTime: {cat_time:.2f}s")
    print("-" * 70)
    print(f"{'Overall':15s}  Acc: {overall_acc:.2%}  Score: {overall_ruler_score:.2f}  AvgTime: {overall_time:.2f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
