"""Transformers 5 cache compatibility for ``llmlingua`` 0.2.2.

``llmlingua`` 0.2.2 predates the transformers ``Cache`` API and assumes
``past_key_values`` is a legacy list of layer pairs (``past_key_values[0][0]``,
``for k, v in past_key_values``).  Transformers 5 returns a ``DynamicCache``
whose iterator yields ``(keys, values, sliding_window)`` triples, so stock
LLMLingua/LongLLMLingua fail with ``ValueError: too many values to unpack``
as soon as iterative compression runs.  ``PairIterDynamicCache`` iterates as
pairs while remaining a native ``DynamicCache`` for the model, and
``CompatPromptCompressor`` converts the legacy list slices back into caches
before every forward call.
"""

from __future__ import annotations

from typing import Optional

import torch
from transformers.cache_utils import Cache, DynamicCache


class PairIterDynamicCache(DynamicCache):
    """DynamicCache that yields ``(keys, values)`` per layer when iterated."""

    def __iter__(self):
        for layer in self.layers:
            if getattr(layer, "is_initialized", False):
                yield layer.keys, layer.values


def _coerce_cache(past_key_values, model_config) -> PairIterDynamicCache:
    """Return a native cache from None, a Cache, or legacy list-of-pairs."""
    if isinstance(past_key_values, PairIterDynamicCache):
        return past_key_values
    if isinstance(past_key_values, Cache):
        pairs = []
        for layer in getattr(past_key_values, "layers", []):
            if getattr(layer, "is_initialized", False):
                pairs.append((layer.keys, layer.values))
        return PairIterDynamicCache(pairs, config=model_config)
    pairs = []
    if past_key_values is not None:
        for item in past_key_values:
            if item is None:
                continue
            key_states, value_states = item[0], item[1]
            if key_states is not None and value_states is not None:
                pairs.append((key_states, value_states))
    return PairIterDynamicCache(pairs, config=model_config)


_COMPAT_CLASS = None


def get_prompt_compressor_class():
    """Build (once) a PromptCompressor subclass with modern-cache ``get_ppl``."""
    global _COMPAT_CLASS
    if _COMPAT_CLASS is not None:
        return _COMPAT_CLASS

    from llmlingua import PromptCompressor

    class CompatPromptCompressor(PromptCompressor):
        def get_ppl(
            self,
            text: str,
            granularity: str = "sentence",
            input_ids=None,
            attention_mask=None,
            past_key_values=None,
            return_kv=False,
            end=None,
            condition_mode: str = "none",
            condition_pos_id: int = 0,
        ):
            if input_ids is None:
                tokenized_text = self.tokenizer(text, return_tensors="pt")
                input_ids = tokenized_text["input_ids"].to(self.device)
                attention_mask = tokenized_text["attention_mask"].to(self.device)

            cache = _coerce_cache(past_key_values, self.model.config)
            past_length = cache.get_seq_length()
            if end is None:
                end = input_ids.shape[1]
            end = min(end, past_length + self.max_position_embeddings)

            if end <= past_length:
                empty = torch.empty(0, device=input_ids.device)
                return (empty, cache) if return_kv else empty

            with torch.no_grad():
                response = self.model(
                    input_ids=input_ids[:, past_length:end],
                    attention_mask=(
                        attention_mask[:, :end] if attention_mask is not None else None
                    ),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = _coerce_cache(response.past_key_values, self.model.config)

            shift_logits = response.logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., past_length + 1 : end].contiguous()
            active = (attention_mask[:, past_length:end] == 1)[..., :-1].view(-1)
            active_logits = shift_logits.view(-1, shift_logits.size(-1))[active]
            active_labels = shift_labels.view(-1)[active]
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            loss = loss_fct(active_logits, active_labels)
            if condition_mode == "before":
                loss = loss[:condition_pos_id]
            elif condition_mode == "after":
                loss = loss[condition_pos_id:]
            res = loss.mean() if granularity == "sentence" else loss
            return (res, cache) if return_kv else res

    _COMPAT_CLASS = CompatPromptCompressor
    return _COMPAT_CLASS
