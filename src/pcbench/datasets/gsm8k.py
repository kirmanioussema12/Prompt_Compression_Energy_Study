"""GSM8K (main) -> PromptSample list with 8 fixed train exemplars as context."""

from __future__ import annotations

from typing import List

from .base import PromptSample


def extract_gsm8k_answer(answer: str) -> str:
    """Return the final numeric answer after the last ``####`` marker."""
    text = str(answer).strip()
    if "####" in text:
        return text.rsplit("####", 1)[1].strip()
    tokens = text.split()
    return tokens[-1].strip() if tokens else ""


def format_gsm8k_examples(rows) -> str:
    return "\n\n".join(
        f"Question: {str(row['question']).strip()}\nAnswer: {str(row['answer']).strip()}"
        for row in rows
    )


def build_gsm8k_samples(
    test_dataset,
    train_dataset,
    n_samples: int = 30,
    n_shot: int = 8,
    seed: int = 42,
) -> List[PromptSample]:
    exemplar_ds = train_dataset.shuffle(seed=seed)
    n_ex = min(n_shot, len(exemplar_ds))
    exemplars = [exemplar_ds[j] for j in range(n_ex)]
    context = format_gsm8k_examples(exemplars)

    shuffled = test_dataset.shuffle(seed=seed)
    n = min(n_samples, len(shuffled))
    samples: List[PromptSample] = []
    for i in range(n):
        row = shuffled[i]
        question = str(row["question"]).strip()
        query = f"Question: {question}\nAnswer:"
        metadata = {
            "n_shot": n_ex,
            "exemplar_train_indices": list(range(n_ex)),
            "gold_raw": str(row["answer"]),
            "seed": seed,
            "shuffled_index": i,
        }
        samples.append(
            PromptSample(
                sample_id=f"gsm8k_test_{i:03d}",
                dataset="gsm8k",
                task="mathematical_reasoning",
                context=context,
                query=query,
                gold=extract_gsm8k_answer(row["answer"]),
                metric="accuracy",
                metadata=metadata,
            )
        )
    return samples
