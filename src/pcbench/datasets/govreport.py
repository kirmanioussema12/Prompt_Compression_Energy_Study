"""GovReport (document/test) -> PromptSample list filtered to a token range."""

from __future__ import annotations

from typing import Callable, List

from .base import PromptSample


def build_govreport_samples(
    dataset,
    count_tokens: Callable[[str], int],
    n_samples: int = 30,
    seed: int = 42,
    min_tokens: int = 1000,
    max_tokens: int = 3000,
) -> List[PromptSample]:
    shuffled = dataset.shuffle(seed=seed)
    samples: List[PromptSample] = []
    scanned = 0
    for i in range(len(shuffled)):
        scanned += 1
        row = shuffled[i]
        report = str(row["report"]).strip()
        summary = str(row["summary"]).strip()
        n_tokens = int(count_tokens(report))
        if not (min_tokens <= n_tokens <= max_tokens):
            continue
        metadata = {
            "report_tokens": n_tokens,
            "summary_tokens": int(count_tokens(summary)),
            "token_filter": {"min": min_tokens, "max": max_tokens},
            "filter_rank": len(samples),
            "shuffled_index": i,
            "scanned_before_match": scanned,
            "seed": seed,
        }
        samples.append(
            PromptSample(
                sample_id=f"govreport_test_{len(samples):03d}",
                dataset="govreport",
                task="summarization",
                context=report,
                query="Summarize the following report:",
                gold=summary,
                metric="rougeL",
                metadata=metadata,
            )
        )
        if len(samples) >= n_samples:
            break
    if len(samples) < n_samples:
        raise RuntimeError(
            f"only found {len(samples)} GovReport documents with {min_tokens}-{max_tokens} "
            f"tokens in {scanned} scanned rows (needed {n_samples})"
        )
    return samples
