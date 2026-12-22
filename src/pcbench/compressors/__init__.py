"""Compressor implementations and factory."""

from __future__ import annotations

from typing import Optional

from .base import BaseCompressor
from .bm25 import BM25Compressor
from .head_tail import HeadTailCompressor
from .identity import IdentityCompressor
from .llmlingua import LLMLinguaCompressor
from .llmlingua2 import LLMLingua2Compressor
from .longllmlingua import LongLLMLinguaCompressor
from .selective_context import SelectiveContextCompressor

__all__ = [
    "BaseCompressor",
    "IdentityCompressor",
    "HeadTailCompressor",
    "BM25Compressor",
    "SelectiveContextCompressor",
    "LLMLinguaCompressor",
    "LongLLMLinguaCompressor",
    "LLMLingua2Compressor",
    "create_compressor",
]


def create_compressor(
    method: str,
    *,
    models_config: Optional[dict] = None,
    methods_config: Optional[dict] = None,
    tokenizer=None,
) -> BaseCompressor:
    """Instantiate a compressor by method name (lazy imports keep startup light)."""
    kwargs = dict(models_config=models_config, methods_config=methods_config, tokenizer=tokenizer)
    if method == "identity":
        return IdentityCompressor()
    if method == "head_tail":
        return HeadTailCompressor(tokenizer=tokenizer)
    if method == "bm25":
        return BM25Compressor(tokenizer=tokenizer)
    if method == "selective_context":
        return SelectiveContextCompressor(tokenizer=tokenizer, models_config=models_config)
    if method == "llmlingua":
        return LLMLinguaCompressor(tokenizer=tokenizer, models_config=models_config)
    if method == "longllmlingua":
        return LongLLMLinguaCompressor(tokenizer=tokenizer, models_config=models_config)
    if method == "llmlingua2":
        return LLMLingua2Compressor(tokenizer=tokenizer, models_config=models_config)
    raise ValueError(f"unknown compressor: {method!r}")
