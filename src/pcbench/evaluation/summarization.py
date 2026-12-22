"""Summarization metrics: ROUGE-1 / ROUGE-2 / ROUGE-L (F1, stemmed)."""

from __future__ import annotations

from typing import Dict

from rouge_score import rouge_scorer

_SCORER = None


def _get_scorer():
    global _SCORER
    if _SCORER is None:
        _SCORER = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
    return _SCORER


def evaluate_summarization(prediction: str, reference: str) -> Dict[str, float]:
    prediction = (prediction or "").strip()
    reference = (reference or "").strip()
    if not prediction or not reference:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    scores = _get_scorer().score(reference, prediction)
    return {
        "rouge1": float(scores["rouge1"].fmeasure),
        "rouge2": float(scores["rouge2"].fmeasure),
        "rougeL": float(scores["rougeL"].fmeasure),
    }
