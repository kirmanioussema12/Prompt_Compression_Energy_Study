"""Target-model interfaces, HuggingFace runner and CUDA helpers."""

from .base import GenerationResult, TargetModel
from .hf_runner import HuggingFaceCausalLM, build_messages

__all__ = ["GenerationResult", "TargetModel", "HuggingFaceCausalLM", "build_messages"]
