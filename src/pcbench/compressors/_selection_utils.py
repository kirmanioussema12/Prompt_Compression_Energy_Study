"""Shared sentence/unit selection under a token budget.

Used by BM25 and Selective Context: rank candidate units, greedily keep those
that fit the target-model token budget (in original order), then fill any
remaining gap with a token-truncated next-best unit so the actual keep ratio
stays close to the requested ratio.
"""

from __future__ import annotations

from typing import Dict, List, Sequence


def _assemble(sentences: Sequence[str], chosen: Dict[int, str]) -> str:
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

    chosen: Dict[int, str] = {}
    for idx in ranked:
        trial = dict(chosen)
        trial[idx] = sentences[idx]
        if tok.count(_assemble(sentences, trial)) <= budget:
            chosen = trial
        if chosen and tok.count(_assemble(sentences, chosen)) >= budget:
            break

    if not chosen:
        # Even the top unit is larger than the whole budget: truncate it.
        return tok.truncate(sentences[ranked[0]], budget)

    out = _assemble(sentences, chosen)
    actual = tok.count(out)

    # Fill an under-budget gap from the next-best unselected units (partial).
    if actual < budget:
        for idx in ranked:
            if idx in chosen:
                continue
            remaining = budget - actual
            if remaining <= 0:
                break
            max_frag = remaining
            while max_frag > 0:
                frag = tok.truncate(sentences[idx], max_frag)
                if not frag:
                    break
                trial = dict(chosen)
                trial[idx] = frag
                trial_text = _assemble(sentences, trial)
                trial_tokens = tok.count(trial_text)
                if trial_tokens <= budget:
                    chosen = trial
                    out = trial_text
                    actual = trial_tokens
                    break
                max_frag -= 1
            if actual >= budget:
                break
    return out
