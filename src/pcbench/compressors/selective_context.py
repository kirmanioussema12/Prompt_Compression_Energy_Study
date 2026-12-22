"""Selective Context: drop low self-information sentences scored by a small LM.

Implements the self-information selection principle of Li et al. (EMNLP 2023)
at sentence granularity: a small causal LM (GPT-2 by default) scores how
surprising each sentence's tokens are given preceding text; sentences with the
highest mean self-information (-log p) are kept until the target-model token
budget is reached.  Long contexts are scored in overlapping 1024-token windows
(GPT-2's position limit).  The scoring model is loaded lazily and kept alive
for the duration of the method block; energy/latency of scoring is measured by
the runner around ``compress()``.
"""

from __future__ import annotations

import bisect
from typing import List, Optional, Sequence

import torch

from .base import BaseCompressor
from ._selection_utils import select_units_with_budget
from ._token_utils import TokenizerAdapter, split_sentences
from pcbench.models.gpu_utils import device_sync, free_cuda_memory


class GPT2SelfInfoScorer:
    """Mean token self-information per sentence under a causal LM."""

    def __init__(self, model, tokenizer, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        cfg = getattr(model, "config", None)
        max_pos = int(
            getattr(cfg, "n_positions", 0)
            or getattr(cfg, "max_position_embeddings", 0)
            or 1024
        )
        self.chunk_size = min(512, max(1, max_pos // 2))
        self.prefix_size = max(0, max_pos - self.chunk_size)

    def _token_nll(self, ids: List[int]) -> List[float]:
        n = len(ids)
        nll = [0.0] * n
        if n == 0:
            return nll
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            for start in range(0, n, self.chunk_size):
                end = min(n, start + self.chunk_size)
                p_start = max(0, start - self.prefix_size)
                window = ids_t[:, p_start:end]
                logits = self.model(input_ids=window).logits
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                t_begin = max(start, 1)  # token 0 has no preceding context
                if t_begin >= end:
                    continue
                rel = torch.arange(t_begin - p_start, end - p_start, device=self.device)
                pred_log_probs = log_probs[0, rel - 1, :]
                targets = window[0, rel]
                vals = -pred_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                for pos, value in zip(range(t_begin, end), vals.detach().cpu().tolist()):
                    nll[pos] = float(value)
        return nll

    def score_sentences(self, sentences: Sequence[str]) -> List[float]:
        sentences = list(sentences)
        if not sentences:
            return []
        joined = "\n".join(sentences)
        try:
            enc = self.tokenizer(
                joined, add_special_tokens=False, return_offsets_mapping=True
            )
            ids = list(enc["input_ids"])
            offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        except Exception:
            # Fallback if a non-fast tokenizer is ever used: approximate spans
            # by tokenizing growing prefixes sentence by sentence.
            ids = list(self.tokenizer(joined, add_special_tokens=False)["input_ids"])
            offsets = []
            char_pos = 0
            for sentence in sentences:
                piece = self.tokenizer(
                    sentence, add_special_tokens=False, return_offsets_mapping=False
                )["input_ids"]
                for _ in piece:
                    # placeholder offsets are filled below
                    offsets.append((-1, -1))
                char_pos += len(sentence) + 1
            # Without offsets, distribute evenly (still deterministic).
            n = len(ids)
            offsets = [(i, i + 1) for i in range(n)]
            joined = "".join(sentences)
        nll = self._token_nll(ids)

        starts = []
        ends = []
        pos = 0
        for sentence in sentences:
            starts.append(pos)
            ends.append(pos + len(sentence))
            pos += len(sentence) + 1  # joining newline

        sums = [0.0] * len(sentences)
        counts = [0] * len(sentences)
        for (char_start, _char_end), score in zip(offsets, nll):
            if char_start < 0:
                continue
            i = bisect.bisect_right(starts, char_start) - 1
            if i < 0 or i >= len(sentences):
                continue
            if char_start >= ends[i]:
                continue  # newline separator token
            sums[i] += score
            counts[i] += 1
        return [sums[i] / counts[i] if counts[i] else 0.0 for i in range(len(sentences))]


class SelectiveContextCompressor(BaseCompressor):
    name = "selective_context"

    def __init__(self, tokenizer=None, models_config: Optional[dict] = None, scorer=None):
        self._tok = TokenizerAdapter(tokenizer)
        self.device = "cpu"
        self.model_name = ""
        self._model = None
        self._model_tokenizer = None
        if scorer is not None:
            self._scorer = scorer
        else:
            if not torch.cuda.is_available():
                self.device = "cpu"
            else:
                self.device = "cuda"
            cfg = ((models_config or {}).get("compressors", {}) or {}).get(
                "selective_context", {}
            )
            self.model_name = cfg.get("model_name", "gpt2")
            self.device = cfg.get("device", self.device)
            self._load_scorer()
            self._scorer = GPT2SelfInfoScorer(
                self._model, self._model_tokenizer, device=self.device
            )

    def _load_scorer(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._model_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        torch_dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, dtype=torch_dtype
        )
        self._model.to(self.device)
        self._model.eval()

    def compress(self, context: str, query: str, keep_ratio: float = 0.5) -> str:
        if not context:
            return ""
        keep_ratio = float(keep_ratio)
        if keep_ratio >= 1.0:
            return context
        if keep_ratio <= 0.0:
            return ""
        original_tokens = self._tok.count(context)
        if original_tokens <= 1:
            return context
        budget = max(1, int(round(original_tokens * keep_ratio)))
        if budget >= original_tokens:
            return context
        sentences = split_sentences(context)
        if not sentences:
            return ""
        if len(sentences) == 1:
            return self._tok.truncate(sentences[0], budget)
        scores = self._scorer.score_sentences(sentences)
        out = select_units_with_budget(sentences, scores, budget, self._tok)
        device_sync(self.device)
        return out

    def close(self) -> None:
        self._scorer = None
        self._model = None
        self._model_tokenizer = None
        free_cuda_memory(self.device if str(self.device).startswith("cuda") else None)
