#!/usr/bin/env python3
"""
convert_ruler_official.py

Convert the official NVIDIA RULER synthetic JSONL outputs into the GAM/GAM-LangGraph
format expected by `gam_langgraph/benchmark/ruler_benchmark.py`.

Official RULER generator (NVIDIA/RULER) produces per-task files:
  <save_dir>/<task_name>/<subset>.jsonl
with entries like:
  {"index": int, "input": str, "outputs": [str]}

GAM expects:
  {"index": int, "context": str, "question": str, "outputs": [...], "example": "", "instruction": "", "task_type": "<task_name>"}

This script:
  - Splits `input` into (context, question) using task templates
  - Strips the generator's instruction/prompt prefix so GAM can prepend its own system prompt
  - Writes a single merged JSONL (default: .gam_runtime/benchmark/data/ruler.jsonl) or per-task outputs.

Usage:
  python gam_langgraph/benchmark/code/convert_ruler_official.py \
      --ruler-dir /path/to/RULER/benchmark/data/ruler_128k \
      --subset test \
      --tasks niah_single_1 niah_multikey_1 \
      --out .gam_runtime/benchmark/data/ruler.jsonl
"""

import argparse
import json
import re
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional


# -----------------------------------------------------------------------------
# Task-specific splitters
# -----------------------------------------------------------------------------

def _strip_answer_prefix(question_line: str) -> str:
    """Remove any trailing answer prefix after the actual question."""
    question_line = question_line.strip()
    # Collapse multi-line questions to a single line.
    q_lines = [l.strip() for l in question_line.splitlines() if l.strip()]
    if q_lines:
        question_line = " ".join(q_lines)
    # Remove leading "Question:" label if present.
    question_line = re.sub(r"^Question:\s*", "", question_line, flags=re.IGNORECASE)
    # Common patterns in RULER templates
    if " Answer:" in question_line:
        question_line = question_line.split(" Answer:")[0]
    if " The special magic" in question_line:
        question_line = question_line.split(" The special magic")[0]
    return question_line.strip()


def split_niah(input_text: str) -> Tuple[str, str]:
    """
    NIAH templates:
      <instruction>\n{context}\n<question>? <answer_prefix>
    """
    lines = [l for l in input_text.split("\n") if l.strip()]
    if not lines:
        return "", ""

    # Question is the last line starting with "What"
    q_idx: Optional[int] = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("What"):
            q_idx = i
            break
    if q_idx is None:
        # Fallback: last line
        q_idx = len(lines) - 1

    question = _strip_answer_prefix(lines[q_idx])

    # Context is everything between the first instruction line and question line
    context_lines = lines[1:q_idx]
    context = "\n".join(context_lines).strip()
    return context, question


def split_with_question_marker(
    input_text: str,
    instruction_prefix: Optional[str] = None,
) -> Tuple[str, str]:
    """
    VT/CWE/FWE/QA templates contain a "Question:" marker on its own line.
    """
    text = input_text.strip()

    # Split at the last Question: occurrence to be safe for QA (has multiple prompts)
    q_match = list(re.finditer(r"\nQuestion:\s*", text))
    if q_match:
        m = q_match[-1]
        before = text[: m.start()]
        after = text[m.start() + 1 :]  # keep "Question:" in after
        question = _strip_answer_prefix(after)
    else:
        # No marker: treat last line as question
        parts = [p for p in text.split("\n") if p.strip()]
        if len(parts) >= 2:
            before, question = "\n".join(parts[:-1]), parts[-1]
        elif parts:
            before, question = parts[0], ""
        else:
            before, question = "", ""

    context = before.strip()

    # Strip instruction prefix if provided
    if instruction_prefix and context.startswith(instruction_prefix):
        context = context[len(instruction_prefix) :].lstrip()

    return context, question.strip()


def split_vt(input_text: str) -> Tuple[str, str]:
    return split_with_question_marker(
        input_text,
        instruction_prefix="Memorize and track the chain(s) of variable assignment hidden in the following text.",
    )


def split_cwe(input_text: str) -> Tuple[str, str]:
    return split_with_question_marker(
        input_text,
        instruction_prefix="Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.",
    )


def split_fwe(input_text: str) -> Tuple[str, str]:
    # FWE prefix is on the same line as context in RULER template.
    prefix = (
        "Read the following coded text and track the frequency of each coded word. "
        "Find the three most frequently appeared coded words."
    )
    return split_with_question_marker(input_text, instruction_prefix=prefix)


def split_qa(input_text: str) -> Tuple[str, str]:
    # QA template repeats an instruction block; we only care about raw documents.
    prefix = "Answer the question based on the given documents. Only give me the answer and do not output any other words."
    return split_with_question_marker(input_text, instruction_prefix=prefix)


SPLITTERS = {
    "niah": split_niah,
    "vt": split_vt,
    "cwe": split_cwe,
    "fwe": split_fwe,
    "qa": split_qa,
}


def get_splitter(task_name: str):
    if task_name.startswith("niah"):
        return SPLITTERS["niah"]
    if task_name.startswith("qa"):
        return SPLITTERS["qa"]
    return SPLITTERS.get(task_name, SPLITTERS["qa"])


# -----------------------------------------------------------------------------
# Conversion
# -----------------------------------------------------------------------------

def convert_task_file(task_file: Path, task_name: str) -> List[Dict[str, Any]]:
    splitter = get_splitter(task_name)
    out: List[Dict[str, Any]] = []

    with task_file.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            input_text = item.get("input", "")
            outputs = item.get("outputs", [])

            context, question = splitter(input_text)

            out.append(
                {
                    "index": item.get("index", line_idx),
                    "context": context,
                    "question": question,
                    "outputs": outputs,
                    "example": "",
                    "instruction": "",
                    "task_type": task_name,
                }
            )

    return out


def main():
    ap = argparse.ArgumentParser(description="Convert official RULER JSONL to GAM format")
    ap.add_argument("--ruler-dir", type=Path, required=True, help="Root folder from NVIDIA/RULER --save_dir")
    ap.add_argument("--subset", type=str, default="test", choices=["validation", "test"], help="Subset file name")
    ap.add_argument("--tasks", nargs="*", default=None, help="Task folders to convert (default: all in ruler-dir)")
    ap.add_argument("--out", type=Path, default=Path(".gam_runtime/benchmark/data/ruler.jsonl"), help="Output merged JSONL")
    ap.add_argument("--per-task", action="store_true", help="Also write per-task JSONLs next to --out")
    args = ap.parse_args()

    ruler_dir: Path = args.ruler_dir
    subset = args.subset

    tasks = args.tasks or [p.name for p in ruler_dir.iterdir() if p.is_dir()]
    merged: List[Dict[str, Any]] = []

    global_idx = 0
    for task in tasks:
        task_file = ruler_dir / task / f"{subset}.jsonl"
        if not task_file.exists():
            print(f"Skipping {task}: no {task_file}")
            continue
        samples = convert_task_file(task_file, task)
        for s in samples:
            s["index"] = global_idx
            global_idx += 1
        merged.extend(samples)

        if args.per_task:
            per_task_path = args.out.parent / f"{task}.jsonl"
            per_task_path.parent.mkdir(parents=True, exist_ok=True)
            with per_task_path.open("w", encoding="utf-8") as f:
                for s in samples:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            print(f"Wrote {len(samples)} -> {per_task_path}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for s in merged:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Wrote merged {len(merged)} samples -> {args.out}")


if __name__ == "__main__":
    main()
