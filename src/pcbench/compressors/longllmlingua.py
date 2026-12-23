"""LongLLMLingua wrapper: question-aware compression with the same library.

The context is passed as sentence chunks so LongLLMLingua's question-aware
context/token ranking is active; the query is used only for conditioning and
is never returned as part of the compressed context (the runner preserves the
original query separately).
"""

from __future__ import annotations

from .llmlingua import LLMLinguaCompressor
from ._token_utils import split_sentences


class LongLLMLinguaCompressor(LLMLinguaCompressor):
    name = "longllmlingua"
    config_key = "longllmlingua"
    long_mode = True

    def _call_compressor(self, context, query: str, keep_ratio: float):
        if not query or not str(query).strip():
            raise ValueError("LongLLMLingua requires a non-empty question")
        chunks = split_sentences(context) if isinstance(context, str) else list(context)
        if not chunks:
            chunks = [context if isinstance(context, str) else "\n".join(context)]
        context_tokens = self._context_budget_tokens("\n".join(chunks))
        target_token = max(1, int(round(context_tokens * keep_ratio)))
        return self._pc.compress_prompt(
            chunks,
            instruction="",
            question=query,
            rate=float(keep_ratio),
            target_token=target_token,
            iterative_size=self._iterative_size_for(context_tokens),
            concate_question=False,
            add_instruction=False,
            # LongLLMLingua recommended question-aware settings
            condition_in_question="after_condition",
            reorder_context="sort",
            dynamic_context_compression_ratio=0.3,
            condition_compare=True,
            context_budget="+100",
            rank_method="longllmlingua",
        )
