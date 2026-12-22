"""Identity baseline: no compression, original context unchanged."""

from __future__ import annotations

from .base import BaseCompressor


class IdentityCompressor(BaseCompressor):
    name = "identity"
    device = "cpu"

    def compress(self, context: str, query: str, keep_ratio: float = 1.0) -> str:
        return context
