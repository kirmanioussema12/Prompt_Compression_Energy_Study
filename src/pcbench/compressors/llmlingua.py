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
        if prompt_compressor is not None:
            self._pc = prompt_compressor
            self.model_name = "injected-prompt-compressor"
            return

        from llmlingua import PromptCompressor

        model_config = dict(cfg.get("model_config", {}) or {})
        if "torch_dtype" not in model_config and "cuda" in str(self.device):
            model_config["torch_dtype"] = "float16"
        self._pc = PromptCompressor(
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

    def _call_compressor(self, context, query: str, keep_ratio: float):
        context_tokens = self._context_budget_tokens(context if isinstance(context, str) else "\n".join(context))
        target_token = max(1, int(round(context_tokens * keep_ratio)))
        return self._pc.compress_prompt(
            context,
            instruction="",
            question=query if self.long_mode else "",
            rate=float(keep_ratio),
            target_token=target_token,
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
