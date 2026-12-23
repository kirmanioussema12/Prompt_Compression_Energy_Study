"""Shared sentence/unit selection under a token budget.

Used by BM25 and Selective Context: rank candidate units, greedily keep those
that fit the target-model token budget (in original order), then fill any
remaining gap with a token-truncated next-best unit so the actual keep ratio
stays close to the requested ratio.

Tokenizer calls are kept O(number of sentences) in the common case: sentence
counts are precomputed, the greedy pass uses additive estimates, and only the
final assembled text plus a few fragment-fit checks are tokenized directly.
"""

from __future__ import annotations

from typing import Dict, List, Sequence


def _assemble(chosen: Dict[int, str]) -> str:
    return "\n".join(chosen[i] for i in sorted(chosen))


def select_units_with_budget(
    sentences: List[str],
    scores: Sequence[float],
    budget: int,
    tok,
) -> str:
    """Select sentences by descending ``scores`` (ties: original order)."""
    if not sentences:
        return ""
    n = len(sentences)
    ranked = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    sentence_counts = [tok.count(s) for s in sentences]
    sep_tokens = tok.count("\n")

    chosen: Dict[int, str] = {}
    est_tokens = 0
    for idx in ranked:
        add = sentence_counts[idx] + (sep_tokens if chosen else 0)
        if est_tokens + add <= budget:
            chosen[idx] = sentences[idx]
            est_tokens += add

    if not chosen:
        # Even the top unit is larger than the whole budget: truncate it.
        return tok.truncate(sentences[ranked[0]], budget)

    out = _assemble(chosen)
    actual = tok.count(out)

    # Guard against tiny boundary-estimate drift: drop the lowest-ranked
    # chosen units until the real token count fits the budget.
    guard = 0
    while actual > budget and chosen and guard < n:
        guard += 1
        for idx in reversed(ranked):
            if idx in chosen:
                del chosen[idx]
                break
        out = _assemble(chosen)
        actual = tok.count(out) if chosen else 0
    if not chosen:
        return tok.truncate(sentences[ranked[0]], budget)

    # Fill any under-budget gap from the next-best unselected units (partial).
    if actual < budget:
        for idx in ranked:
            if idx in chosen:
                continue
            remaining = budget - actual
            if remaining <= 0:
                break
            max_frag = remaining
            for _attempt in range(4):
                frag = tok.truncate(sentences[idx], max_frag)
                if not frag:
                    break
                trial = dict(chosen)
                trial[idx] = frag
                trial_text = _assemble(trial)
                trial_tokens = tok.count(trial_text)
                if trial_tokens <= budget:
                    chosen = trial
                    out = trial_text
                    actual = trial_tokens
                    break
                # shrink by the observed overshoot instead of one token at a time
                overshoot = trial_tokens - budget
                max_frag = max(0, max_frag - max(1, overshoot))
            if actual >= budget:
                break
    return out
