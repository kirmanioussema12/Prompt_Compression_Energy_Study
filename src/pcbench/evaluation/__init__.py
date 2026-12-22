"""Task-specific evaluation metrics and a sample dispatcher."""

from __future__ import annotations

from typing import Dict

from .code import evaluate_mbpp, extract_code, run_mbpp_tests
from .math import evaluate_math, extract_gsm8k_prediction, numeric_equal
from .qa import evaluate_qa, exact_match, f1_score, normalize_answer
from .summarization import evaluate_summarization

__all__ = [
    "normalize_answer",
    "exact_match",
    "f1_score",
    "evaluate_qa",
    "extract_gsm8k_prediction",
    "numeric_equal",
    "evaluate_math",
    "extract_code",
    "run_mbpp_tests",
    "evaluate_mbpp",
    "evaluate_summarization",
    "evaluate_prediction",
]


def evaluate_prediction(prediction: str, sample) -> Dict:
    """Score ``prediction`` against a ``PromptSample``.

    Returns ``quality_metric``, scalar ``quality_score`` and ``quality_details``.
    """
    dataset = sample.dataset
    if dataset == "hotpotqa":
        details = evaluate_qa(prediction, sample.gold)
        return {
            "quality_metric": "f1",
            "quality_score": details["f1"],
            "quality_details": details,
        }
    if dataset == "gsm8k":
        details = evaluate_math(prediction, sample.gold)
        return {
            "quality_metric": "accuracy",
            "quality_score": details["accuracy"],
            "quality_details": details,
        }
    if dataset == "mbpp":
        meta = sample.metadata or {}
        details = evaluate_mbpp(
            prediction,
            meta.get("test_list", []),
            meta.get("test_imports", []),
        )
        return {
            "quality_metric": "pass@1",
            "quality_score": 1.0 if details["passed"] else 0.0,
            "quality_details": details,
        }
    if dataset == "govreport":
        details = evaluate_summarization(prediction, sample.gold)
        return {
            "quality_metric": "rougeL",
            "quality_score": details["rougeL"],
            "quality_details": details,
        }
    raise ValueError(f"unknown dataset {dataset!r}")
