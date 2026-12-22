"""Tokenizer adapter used by compressors to enforce token budgets.

With an HF tokenizer (the target model's), token budgets and measured ratios use
exactly the same tokenizer as the runner.  Without one (unit tests / CPU-only
helpers), a deterministic whitespace tokenizer is used.
"""

from __future__ import annotations

import re
from typing import List


class WhitespaceTokenizer:
    """Tiny tokenizer fallback: whitespace-delimited pieces as IDs."""

    def encode(self, text: str) -> List[str]:
        return (text or "").split()

    def decode(self, ids) -> str:
        return " ".join(str(t) for t in ids)

    def count(self, text: str) -> int:
        return len((text or "").split())


class TokenizerAdapter:
    def __init__(self, tokenizer=None):
        self._hf = tokenizer if hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode") else None
        self._fallback = WhitespaceTokenizer()

    def encode(self, text: str) -> list:
        if self._hf is None:
            return self._fallback.encode(text)
        ids = self._hf.encode(text, add_special_tokens=False)
        return list(ids)

    def decode(self, ids) -> str:
        if not ids:
            return ""
        if self._hf is None:
            return self._fallback.decode(ids)
        return self._hf.decode(ids, skip_special_tokens=True)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._hf is None:
            return self._fallback.count(text)
        return len(self._hf.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Return the longest prefix of ``text`` with at most ``max_tokens`` tokens."""
        if max_tokens <= 0:
            return ""
        if self.count(text) <= max_tokens:
            return text
        ids = self.encode(text)[:max_tokens]
        out = self.decode(ids)
        # decode/encode round-trips can occasionally differ by a token
        while self.count(out) > max_tokens and ids:
            ids = ids[:-1]
            out = self.decode(ids)
        return out


_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def bm25_words(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _split_prose(block: str) -> List[str]:
    block = " ".join(block.split())
    if not block:
        return []
    return [s.strip() for s in _SENT_SPLIT_RE.split(block) if s.strip()]


def split_sentences(text: str) -> List[str]:
    """Split prose/code contexts into sentence-like units for BM25 selection."""
    sentences: List[str] = []
    for block in re.split(r"\n\s*\n", text or ""):
        block = block.strip()
        if not block:
            continue
        if "```" in block or re.search(r"(?m)^\s*(def |class |import |from )", block):
            # Keep lines (especially code lines) as candidate units; skip fences.
            for line in block.splitlines():
                line = line.strip()
                if not line or line.startswith("```"):
                    continue
                if len(line) > 80 and (". " in line or "? " in line):
                    sentences.extend(_split_prose(line))
                else:
                    sentences.append(line)
        else:
            sentences.extend(_split_prose(block))
    return sentences
