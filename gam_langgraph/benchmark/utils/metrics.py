"""
Evaluation Metrics for GAM LangGraph.

Provides metrics for:
- RULER benchmark (specialized answer matching)
- HotpotQA (F1, EM)
- General QA evaluation
"""
import re
import string
from collections import Counter
from typing import List


def ruler_string_match_part(preds: List[str], refs: List[List[str]]) -> float:
    """
    Official NVIDIA/RULER "string_match_part" metric.

    For each sample: score 1 if ANY reference string is a substring of pred (case-insensitive).
    Overall score is averaged and scaled to [0, 100].
    """
    if not preds:
        return 0.0

    per_sample = []
    for pred, ref in zip(preds, refs):
        pred_l = (pred or "").lower()
        ref_list = ref or []
        hit = 0.0
        for r in ref_list:
            r_l = str(r or "").lower()
            if r_l and r_l in pred_l:
                hit = 1.0
                break
        per_sample.append(hit)

    return round(sum(per_sample) / len(per_sample) * 100.0, 2)


def ruler_string_match_all(preds: List[str], refs: List[List[str]]) -> float:
    """
    Official NVIDIA/RULER "string_match_all" metric.

    For each sample: fraction of reference strings present as substrings in pred (case-insensitive).
    Overall score is averaged and scaled to [0, 100].
    """
    if not preds:
        return 0.0

    per_sample = []
    for pred, ref in zip(preds, refs):
        pred_l = (pred or "").lower()
        ref_list = [str(r) for r in (ref or []) if r is not None]
        if not ref_list:
            per_sample.append(0.0)
            continue
        hits = sum(1.0 for r in ref_list if r and r.lower() in pred_l)
        per_sample.append(hits / len(ref_list))

    return round(sum(per_sample) / len(per_sample) * 100.0, 2)


def compute_ruler_official_score(
    predictions: List[str],
    ground_truths: List[List[str]],
    task_type: str,
) -> float:
    """
    Compute the official NVIDIA/RULER score for a task.

    - QA tasks ("qa", "qa_1", "qa_2", ...) use string_match_part
    - Everything else uses string_match_all
    """
    t = (task_type or "").lower()
    if t == "qa" or t.startswith("qa"):
        return ruler_string_match_part(predictions, ground_truths)
    return ruler_string_match_all(predictions, ground_truths)


def normalize_answer(text: str) -> str:
    """
    Standard answer normalization (HotpotQA style).
    
    - Lowercase
    - Remove punctuation
    - Remove articles (a, an, the)
    - Normalize whitespace
    """
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(text))))


def normalize_text_ruler(text: str) -> str:
    """
    RULER-specific text normalization.
    
    - Lowercase
    - Remove punctuation (keep alphanumeric and spaces)
    - Normalize whitespace
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def evaluate_answer_ruler(model_response: str, ground_truth_outputs: List[str]) -> bool:
    """
    RULER-specific answer evaluation.
    
    Must match ALL ground truth answers using 3-level matching:
    1. Direct lowercase containment
    2. Normalized containment
    3. Word-level matching (all important words present)
    
    Args:
        model_response: Model's answer
        ground_truth_outputs: List of expected answers
        
    Returns:
        True if ALL answers are found in response
    """
    if not ground_truth_outputs or not model_response:
        return False

    model_response_lower = model_response.lower()
    model_response_normalized = normalize_text_ruler(model_response)

    # Deduplicate answers while preserving order
    unique_answers = list(dict.fromkeys(ground_truth_outputs))

    for answer in unique_answers:
        answer_str = str(answer).strip()
        if not answer_str:
            continue

        answer_lower = answer_str.lower()
        
        # Check 1: Direct lowercase containment
        if answer_lower in model_response_lower:
            continue

        answer_normalized = normalize_text_ruler(answer_str)
        
        # Check 2: Normalized containment
        if answer_normalized in model_response_normalized:
            continue

        # Check 3: Word-level matching (all important words present)
        answer_words = [w for w in answer_normalized.split() if len(w) > 2]
        if answer_words and all(word in model_response_normalized for word in answer_words):
            continue

        # Answer not found
        return False

    return True


def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    Compute F1 score (word-level overlap).
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        F1 score (0.0 to 1.0)
    """
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    
    if not pred_tokens or not gold_tokens:
        return 0.0
    
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_em(prediction: str, ground_truth: str) -> float:
    """
    Compute Exact Match score.
    
    Args:
        prediction: Predicted answer
        ground_truth: Ground truth answer
        
    Returns:
        1.0 if exact match, 0.0 otherwise
    """
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_accuracy(
    predictions: List[str], 
    ground_truths: List[List[str]],
    use_ruler_eval: bool = False
) -> dict:
    """
    Compute accuracy over a list of predictions.
    
    Args:
        predictions: List of model predictions
        ground_truths: List of ground truth lists
        use_ruler_eval: Use RULER-specific evaluation
        
    Returns:
        Dict with accuracy, correct count, total
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Predictions and ground truths must have same length")
    
    correct = 0
    for pred, gts in zip(predictions, ground_truths):
        if use_ruler_eval:
            if evaluate_answer_ruler(pred, gts):
                correct += 1
        else:
            # Standard: match any ground truth
            normalized_pred = normalize_answer(pred)
            if any(normalized_pred == normalize_answer(gt) for gt in gts):
                correct += 1
    
    return {
        "accuracy": correct / len(predictions) if predictions else 0.0,
        "correct": correct,
        "total": len(predictions)
    }


__all__ = [
    "normalize_answer",
    "normalize_text_ruler",
    "evaluate_answer_ruler",
    "ruler_string_match_part",
    "ruler_string_match_all",
    "compute_ruler_official_score",
    "compute_f1",
    "compute_em",
    "compute_accuracy"
]
