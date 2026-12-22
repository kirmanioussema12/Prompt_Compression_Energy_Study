"""Unit tests for rule-based and BM25 compressors + keep-ratio control."""

from __future__ import annotations

import pytest

from pcbench.compressors import BM25Compressor, HeadTailCompressor, create_compressor
from pcbench.compressors._token_utils import split_sentences


class WordTokenizer:
    """Deterministic whitespace tokenizer exposing HF-like encode/decode."""

    def encode(self, text, add_special_tokens=False):
        return (text or "").split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


CTX = " ".join(f"word{i}" for i in range(100)) + "."
QUERY = "What is word99?"


def test_head_tail_preserves_query_by_interface_and_budget():
    tok = WordTokenizer()
    comp = HeadTailCompressor(tokenizer=tok)
    for ratio in (0.75, 0.5, 0.25):
        out = comp.compress(CTX, QUERY, ratio)
        n_out = len(out.split())
        n_orig = len(CTX.split())
        assert abs(n_out / n_orig - ratio) <= 0.03, (ratio, n_out, n_orig)
        # first and last content words survive
        assert out.split()[0] == "word0"
        assert out.split()[-1].rstrip(".") == "word99"
    assert comp.compress(CTX, QUERY, 1.0) == CTX
    assert comp.compress("", QUERY, 0.5) == ""


def test_head_tail_no_tokenizer_fallback():
    comp = HeadTailCompressor()
    out = comp.compress(CTX, QUERY, 0.5)
    assert 45 <= len(out.split()) <= 55


def test_bm25_selects_query_relevant_sentences():
    tok = WordTokenizer()
    context = (
        "The cat sat on the mat near the window. "
        "Birds fly south for the winter every year. "
        "Paris is the capital city of France and a major European hub. "
        "The recipe calls for two eggs and a cup of flour. "
        "France has a long history and many famous museums."
    )
    comp = BM25Compressor(tokenizer=tok)
    out = comp.compress(context, "What is the capital of France?", 0.5)
    assert "Paris" in out or "France" in out
    n_orig = len(context.split())
    n_out = len(out.split())
    assert 0 < n_out <= round(n_orig * 0.5) + 2
    assert abs(n_out / n_orig - 0.5) <= 0.15


def test_bm25_ratio_control_on_long_context_and_fallback():
    tok = WordTokenizer()
    sentences = [
        f"Sentence number {i} talks about topic{i} and some general background text."
        for i in range(30)
    ]
    context = " ".join(sentences)
    query = "Explain topic17 in detail."
    comp = BM25Compressor(tokenizer=tok)
    for ratio in (0.75, 0.5, 0.25):
        out = comp.compress(context, query, ratio)
        n_orig = len(tok.encode(context))
        n_out = len(tok.encode(out))
        assert abs(n_out / n_orig - ratio) <= 0.08, (ratio, n_out, n_orig)
        assert "topic17" in out
    # single-sentence context falls back to token truncation
    single = "Only one very long sentence with lots of words " * 1
    out = comp.compress(single, "words", 0.5)
    assert 0 < len(out.split()) <= len(single.split())
    # no matching query tokens still respects budget
    out = comp.compress(context, "zzzzzz", 0.25)
    assert abs(len(out.split()) / len(tok.encode(context)) - 0.25) <= 0.08
    # empty handling
    assert comp.compress("", query, 0.5) == ""


def test_split_sentences_handles_prose_and_code_blocks():
    text = (
        "First sentence. Second sentence!\n\n"
        "Problem: Write add.\nSolution:\n```python\ndef add(a,b):\n    return a+b\n```"
    )
    sents = split_sentences(text)
    assert "First sentence." in sents and "Second sentence!" in sents
    assert any("def add" in s for s in sents)
    assert all("```" not in s for s in sents)


def test_factory_exposes_step6_methods():
    tok = WordTokenizer()
    assert isinstance(create_compressor("head_tail", tokenizer=tok), HeadTailCompressor)
    assert isinstance(create_compressor("bm25", tokenizer=tok), BM25Compressor)
