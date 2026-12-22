"""Rule-based head+tail token truncation."""

from __future__ import annotations

from .base import BaseCompressor
from ._token_utils import TokenizerAdapter


class HeadTailCompressor(BaseCompressor):
    name = "head_tail"
    device = "cpu"

    def __init__(self, tokenizer=None, separator: str = "\n...\n"):
        self._tok = TokenizerAdapter(tokenizer)
        self.separator = separator

    def compress(self, context: str, query: str, keep_ratio: float = 0.5) -> str:
        if not context:
            return ""
        keep_ratio = float(keep_ratio)
        if keep_ratio >= 1.0:
            return context
        if keep_ratio <= 0.0:
            return ""
        ids = self._tok.encode(context)
        original = len(ids)
        if original <= 1:
            return context
        budget = max(1, int(round(original * keep_ratio)))
        if budget >= original:
            return context

        sep_ids = self._tok.encode(self.separator)
        # If the budget is too tiny for head + separator + tail, keep a head prefix.
        if budget <= len(sep_ids) + 1:
            return self._tok.decode(ids[:budget])

        usable = budget - len(sep_ids)
        head_n = (usable + 1) // 2
        tail_n = usable - head_n

        def build() -> str:
            parts = ids[:head_n]
            if head_n > 0 and tail_n > 0:
                parts = parts + sep_ids + ids[-tail_n:]
            elif tail_n > 0:
                parts = ids[-tail_n:]
            return self._tok.decode(parts)

        out = build()
        # Decode/encode round-trip can add a token; trim until inside the budget.
        guard = 0
        while self._tok.count(out) > budget and (head_n > 0 or tail_n > 0) and guard < 64:
            guard += 1
            if head_n >= tail_n and head_n > 0:
                head_n -= 1
            elif tail_n > 0:
                tail_n -= 1
            out = build()
        return out
