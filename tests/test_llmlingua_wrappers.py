"""Unit tests for LLMLingua/LLMLingua-2 wrappers using injected fake library objects."""

from __future__ import annotations

import pytest

from pcbench.compressors import (
    LLMLingua2Compressor,
    LLMLinguaCompressor,
    LongLLMLinguaCompressor,
)


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return (text or "").split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class FakePC:
    def __init__(self, output="compressed context"):
        self.output = output
        self.calls = []

    def get_token_length(self, text, add_special_tokens=True):
        return len((text or "").split())

    def compress_prompt(self, context, **kwargs):
        self.calls.append((context, kwargs))
        return {"compressed_prompt": self.output}


def test_llmlingua_arguments_and_bypass():
    pc = FakePC()
    comp = LLMLinguaCompressor(tokenizer=WordTokenizer(), prompt_compressor=pc)
    ctx = " ".join(f"w{i}" for i in range(100))
    out = comp.compress(ctx, "What is it?", 0.5)
    assert out == "compressed context"
    context, kwargs = pc.calls[0]
    assert context == ctx
    assert kwargs["question"] == ""
    assert kwargs["rank_method"] == "llmlingua"
    assert kwargs["concate_question"] is False
    assert kwargs["target_token"] == 50
    assert kwargs["rate"] == 0.5
    assert comp.compress(ctx, "q", 1.0) == ctx
    assert comp.compress("", "q", 0.5) == ""


def test_longllmlingua_uses_question_aware_chunks():
    pc = FakePC("long compressed")
    comp = LongLLMLinguaCompressor(tokenizer=WordTokenizer(), prompt_compressor=pc)
    ctx = "First sentence about apples. Second sentence about oranges. Third."
    out = comp.compress(ctx, "What about oranges?", 0.5)
    assert out == "long compressed"
    chunks, kwargs = pc.calls[0]
    assert isinstance(chunks, list) and len(chunks) >= 2
    assert kwargs["question"] == "What about oranges?"
    assert kwargs["rank_method"] == "longllmlingua"
    assert kwargs["condition_in_question"] == "after_condition"
    assert kwargs["condition_compare"] is True
    assert kwargs["reorder_context"] == "sort"
    assert kwargs["concate_question"] is False
    assert kwargs["target_token"] >= 1
    with pytest.raises(ValueError):
        comp.compress(ctx, "   ", 0.5)


def test_llmlingua2_arguments_and_bypass():
    pc = FakePC("lingua2 compressed")
    comp = LLMLingua2Compressor(tokenizer=WordTokenizer(), prompt_compressor=pc)
    ctx = "some context words here " * 10
    out = comp.compress(ctx, "query", 0.75)
    assert out == "lingua2 compressed"
    context, kwargs = pc.calls[0]
    assert context == ctx
    assert kwargs["rate"] == 0.75
    assert kwargs["target_token"] == -1
    assert kwargs["use_context_level_filter"] is False
    assert kwargs["use_token_level_filter"] is True
    assert comp.compress(ctx, "query", 1.0) == ctx


def test_llmlingua_iterative_size_adapts_for_short_contexts():
    pc = FakePC()
    comp = LLMLinguaCompressor(tokenizer=WordTokenizer(), prompt_compressor=pc)
    short_ctx = " ".join(f"w{i}" for i in range(100))
    comp.compress(short_ctx, "q", 0.5)
    assert pc.calls[0][1]["iterative_size"] == 50
    long_ctx = " ".join(f"w{i}" for i in range(500))
    comp.compress(long_ctx, "q", 0.5)
    assert pc.calls[1][1]["iterative_size"] == 200
    # Explicit configuration overrides the heuristic.
    comp.iterative_size = 64
    comp.compress(long_ctx, "q", 0.5)
    assert pc.calls[2][1]["iterative_size"] == 64


def test_longllmlingua_passes_iterative_size():
    pc = FakePC("long compressed")
    comp = LongLLMLinguaCompressor(tokenizer=WordTokenizer(), prompt_compressor=pc)
    ctx = " ".join(f"w{i}" for i in range(100))
    comp.compress(ctx, "q", 0.5)
    assert pc.calls[0][1]["iterative_size"] == 50
