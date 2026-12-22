"""HotpotQA (distractor, validation) -> PromptSample list."""

from __future__ import annotations

from typing import List

from .base import PromptSample


def format_hotpot_context(context: dict) -> str:
    """Join the 10 distractor paragraphs as ``Title: sentence ...`` blocks."""
    titles = context.get("title", []) or []
    sentences = context.get("sentences", []) or []
    paragraphs = []
    for title, sents in zip(titles, sentences):
        text = " ".join(str(s).strip() for s in sents if str(s).strip())
        paragraphs.append(f"{title}: {text}")
    return "\n\n".join(paragraphs)


def build_hotpotqa_samples(dataset, n_samples: int = 30, seed: int = 42) -> List[PromptSample]:
    shuffled = dataset.shuffle(seed=seed)
    n = min(n_samples, len(shuffled))
    samples: List[PromptSample] = []
    for i in range(n):
        row = shuffled[i]
        context = format_hotpot_context(row["context"])
        question = str(row["question"]).strip()
        query = (
            f"Question: {question}\n"
            "Answer with a short final answer."
        )
        sf = row.get("supporting_facts", {}) or {}
        metadata = {
            "original_id": row.get("id", ""),
            "type": row.get("type", ""),
            "level": row.get("level", ""),
            "n_paragraphs": len(row["context"].get("title", []) or []),
            "supporting_facts": {
                "title": list(sf.get("title", []) or []),
                "sent_id": list(sf.get("sent_id", []) or []),
            },
            "seed": seed,
            "shuffled_index": i,
        }
        samples.append(
            PromptSample(
                sample_id=f"hotpotqa_val_{i:03d}",
                dataset="hotpotqa",
                task="question_answering",
                context=context,
                query=query,
                gold=str(row["answer"]).strip(),
                metric="f1",
                metadata=metadata,
            )
        )
    return samples
