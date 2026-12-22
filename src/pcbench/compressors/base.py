"""Base interface for context compressors."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseCompressor(ABC):
    """Compress only ``context``; the caller always preserves ``query`` verbatim.

    ``keep_ratio`` is the target fraction of the *original context tokens* to
    keep (e.g. 0.75 = drop about 25%).  Actual token counts are measured by the
    runner with the target model tokenizer, never assumed.
    """

    name: str = ""
    device: str = "cpu"

    @abstractmethod
    def compress(self, context: str, query: str, keep_ratio: float) -> str:
        """Return the compressed context (query is not included in the return)."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any model/GPU memory held by the compressor."""

    def __enter__(self) -> "BaseCompressor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
