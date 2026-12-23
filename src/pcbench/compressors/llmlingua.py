"""LLMLingua wrapper (token-level compression with a small causal LM compressor).

Deviation from the paper: the compressor LM is the configured 0.5B
Qwen2.5-Instruct model rather than 7B, because a 7B compressor does not fit
the 4 GB RTX 2050 alongside the target model.
"""

from __future__ import annotations

from typing import Optional

from .base import BaseCompressor
from ._token_utils import TokenizerAdapter
from pcbench.models.gpu_utils import device_sync, free_cuda_memory


class LLMLinguaCompressor(BaseCompressor):
    name = "llmlingua"
    config_key = "llmlingua"
    long_mode = False

    def __init__(
        self,
        tokenizer=None,
        models_config: Optional[dict] = None,
        prompt_compressor=None,
    ):
        self._tok = TokenizerAdapter(tokenizer)
        cfg = ((models_config or {}).get("compressors", {}) or {}).get(self.config_key, {})
        self.model_name = cfg.get(
            "model_name", "Qwen/Qwen2.5-0.5B-Instruct"
        )
        self.device = cfg.get("device", "cuda")
        self.iterative_size = cfg.get("iterative_size")
        if prompt_compressor is not None:
            self._pc = prompt_compressor
            self.model_name = "injected-prompt-compressor"
            return

        from ._llmlingua_compat import get_prompt_compressor_class

        prompt_compressor_cls = get_prompt_compressor_class()
        model_config = dict(cfg.get("model_config", {}) or {})
        if "torch_dtype" not in model_config and "cuda" in str(self.device):
            model_config["torch_dtype"] = "float16"
        self._pc = prompt_compressor_cls(
            model_name=self.model_name,
            device_map=self.device,
            model_config=model_config,
            use_llmlingua2=False,
        )

    def _context_budget_tokens(self, context: str) -> int:
        try:
            length = self._pc.get_token_length(context, add_special_tokens=False)
            return int(length)
        except Exception:
            return self._tok.count(context)

    def _iterative_size_for(self, context_tokens: int) -> int:
        """Use the paper default (200) for normal prompts; shrink for short ones.

        LLMLingua's iterative loop does nothing when the prompt is shorter than
        ``iterative_size`` (e.g. the 183-token MBPP context).  Using half the
        context length (at least 16 tokens) guarantees at least two chunks and
        lets compression actually run on short prompts.
        """
        if self.iterative_size:
            return max(1, int(self.iterative_size))
        default = 200
        if context_tokens < default:
            return max(16, context_tokens // 2)
        return default

    def _call_compressor(self, context, query: str, keep_ratio: float):
        context_tokens = self._context_budget_tokens(context if isinstance(context, str) else "\n".join(context))
        target_token = max(1, int(round(context_tokens * keep_ratio)))
        return self._pc.compress_prompt(
            context,
            instruction="",
            question=query if self.long_mode else "",
            rate=float(keep_ratio),
            target_token=target_token,
            iterative_size=self._iterative_size_for(context_tokens),
            concate_question=False,
            add_instruction=False,
            rank_method="longllmlingua" if self.long_mode else "llmlingua",
        )

    def compress(self, context: str, query: str, keep_ratio: float = 0.5) -> str:
        if not context:
            return ""
        keep_ratio = float(keep_ratio)
        if keep_ratio >= 1.0:
            return context
        if keep_ratio <= 0.0:
            return ""
        if context.count(" ") + 1 <= 1 and len(context.strip()) < 2:
            return context
        result = self._call_compressor(context, query, keep_ratio)
        out = result.get("compressed_prompt", "") if isinstance(result, dict) else str(result)
        out = (out or "").strip()
        device_sync(self.device)
        return out

    def close(self) -> None:
        self._pc = None
        free_cuda_memory(self.device if str(self.device).startswith("cuda") else None)
