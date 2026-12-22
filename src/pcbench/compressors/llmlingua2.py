"""LLMLingua-2 wrapper: trained BERT-base token-classification compressor."""

from __future__ import annotations

from typing import Optional

from .base import BaseCompressor
from ._token_utils import TokenizerAdapter
from pcbench.models.gpu_utils import device_sync, free_cuda_memory


class LLMLingua2Compressor(BaseCompressor):
    name = "llmlingua2"

    def __init__(
        self,
        tokenizer=None,
        models_config: Optional[dict] = None,
        prompt_compressor=None,
    ):
        self._tok = TokenizerAdapter(tokenizer)
        cfg = ((models_config or {}).get("compressors", {}) or {}).get("llmlingua2", {})
        self.model_name = cfg.get(
            "model_name",
            "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
        )
        self.device = cfg.get("device", "cuda")
        if prompt_compressor is not None:
            self._pc = prompt_compressor
            self.model_name = "injected-prompt-compressor"
            return

        from llmlingua import PromptCompressor

        llmlingua2_config = dict(cfg.get("llmlingua2_config", {}) or {})
        llmlingua2_config.setdefault("max_batch_size", 50)
        llmlingua2_config.setdefault("max_force_token", 100)
        self._pc = PromptCompressor(
            model_name=self.model_name,
            device_map=self.device,
            use_llmlingua2=True,
            llmlingua2_config=llmlingua2_config,
        )

    def compress(self, context: str, query: str, keep_ratio: float = 0.5) -> str:
        if not context:
            return ""
        keep_ratio = float(keep_ratio)
        if keep_ratio >= 1.0:
            return context
        if keep_ratio <= 0.0:
            return ""
        result = self._pc.compress_prompt(
            context,
            rate=keep_ratio,
            target_token=-1,
            use_context_level_filter=False,
            use_token_level_filter=True,
        )
        out = result.get("compressed_prompt", "") if isinstance(result, dict) else str(result)
        out = (out or "").strip()
        device_sync(self.device)
        return out

    def close(self) -> None:
        self._pc = None
        free_cuda_memory(self.device if str(self.device).startswith("cuda") else None)
