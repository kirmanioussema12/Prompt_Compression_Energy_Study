"""GSM8K answer extraction and numeric accuracy."""

from __future__ import annotations

import re
from typing import Dict, Optional

_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{\s*([^}]*)\}")
_ANSWER_IS_RE = re.compile(
    r"(?:final\s+answer|answer|result|total)\s*(?:is|:|=)\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def normalize_number(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return format(number, ".12g")


def extract_gsm8k_prediction(text: str) -> Optional[str]:
    """Extract the final numeric answer from a model response."""
    if not text:
        return None
    matches = _HASH_RE.findall(text)
    if matches:
        return normalize_number(matches[-1])
    boxed = _BOXED_RE.findall(text)
    if boxed:
        nums = _NUMBER_RE.findall(boxed[-1])
        if nums:
            return normalize_number(nums[-1])
    m = _ANSWER_IS_RE.findall(text)
    if m:
        return normalize_number(m[-1])
    nums = _NUMBER_RE.findall(text)
    if nums:
        return normalize_number(nums[-1])
    return None


def numeric_equal(prediction: Optional[str], gold) -> bool:
    pred_norm = normalize_number(prediction)
    gold_norm = normalize_number(gold)
    if pred_norm is None or gold_norm is None:
        return False
    try:
        return abs(float(pred_norm) - float(gold_norm)) < 1e-6
    except ValueError:
        return pred_norm == gold_norm


def evaluate_math(prediction_text: str, gold: str) -> Dict:
    extracted = extract_gsm8k_prediction(prediction_text)
    correct = numeric_equal(extracted, gold)
    return {
        "extracted": extracted,
        "gold": str(gold),
        "correct": bool(correct),
        "accuracy": 1.0 if correct else 0.0,
    }
