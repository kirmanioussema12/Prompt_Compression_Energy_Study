"""Interfaces and result types for target LLMs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class GenerationResult:
    """Everything recorded for one target-model generation."""

    text: str
    prompt_tokens: int
    output_tokens: int
    prefill_latency_s: float
    decode_latency_s: float
    e2e_latency_s: float
    prefill_energy_gpu_j: Optional[float] = None
    decode_energy_gpu_j: Optional[float] = None
    target_energy_gpu_j: Optional[float] = None
    prefill_energy_cpu_j: Optional[float] = None
    decode_energy_cpu_j: Optional[float] = None
    peak_gpu_mem_mb: float = 0.0
    gpu_temp_start_c: Optional[float] = None
    gpu_temp_end_c: Optional[float] = None
    gpu_backend: str = ""
    finish_reason: str = "length"
    model_name: str = ""
    decode_mode: str = "eager_dynamic_cache"

    @property
    def decode_tokens_per_s(self) -> Optional[float]:
        """Throughput of tokens generated during the decode phase (excludes the first token)."""
        decode_tokens = max(self.output_tokens - 1, 0)
        if decode_tokens == 0 or self.decode_latency_s <= 0:
            return None
        return decode_tokens / self.decode_latency_s

    @property
    def prefill_tokens_per_s(self) -> Optional[float]:
        if self.prefill_latency_s <= 0:
            return None
        return self.prompt_tokens / self.prefill_latency_s

    def to_dict(self) -> dict:
        return asdict(self)


class TargetModel(ABC):
    """Common interface every target LLM runner must implement."""

    name: str = ""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens of ``text`` with the target model's tokenizer."""
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        context: str,
        query: str,
        max_new_tokens: int = 256,
        *,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        meter=None,
        system_prompt: Optional[str] = None,
    ) -> GenerationResult:
        """Generate an answer given compressible ``context`` and preserved ``query``.

        If ``meter`` is an already-started ``EnergyMeter``, prefill/decode GPU
        (and CPU, if available) energies are recorded; otherwise energy fields
        stay ``None``.
        """
        raise NotImplementedError
