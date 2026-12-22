"""BM25 sentence selection against the preserved query (CPU, no extra LM)."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from .base import BaseCompressor
from ._selection_utils import select_units_with_budget
from ._token_utils import TokenizerAdapter, bm25_words, split_sentences
from .head_tail import HeadTailCompressor


class BM25Compressor(BaseCompressor):
    name = "bm25"
    device = "cpu"

    def __init__(self, tokenizer=None):
        self._tok = TokenizerAdapter(tokenizer)
        self._fallback = HeadTailCompressor(tokenizer=tokenizer)

    def compress(self, context: str, query: str, keep_ratio: float = 0.5) -> str:
        if not context:
            return ""
        keep_ratio = float(keep_ratio)
        if keep_ratio >= 1.0:
            return context
        if keep_ratio <= 0.0:
            return ""
        original_tokens = self._tok.count(context)
        if original_tokens <= 1:
            return context
        budget = max(1, int(round(original_tokens * keep_ratio)))
        if budget >= original_tokens:
            return context

        sentences = split_sentences(context)
        if len(sentences) <= 1:
            return self._fallback.compress(context, query, keep_ratio)

        corpus = [bm25_words(s) for s in sentences]
        query_words = bm25_words(query)
        if query_words and any(corpus):
            try:
                bm25 = BM25Okapi(corpus)
                scores = list(bm25.get_scores(query_words))
            except Exception:
                scores = [0.0] * len(sentences)
        else:
            scores = [0.0] * len(sentences)
        return select_units_with_budget(sentences, scores, budget, self._tok)
