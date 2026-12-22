"""HuggingFace causal-LM runner with manual prefill/decode timing and energy phases.

Instead of calling ``model.generate()`` we run the two phases explicitly:

1. **Prefill** — one forward pass over all prompt tokens to build the KV cache
   and pick the first output token.
2. **Decode** — one forward pass per subsequent token, reusing the KV cache,
   until EOS or ``max_new_tokens``.

That lets us put energy-meter snapshots and wall-clock timers exactly around
prefill and decode, which is the core measurement of the benchmark.

Decode acceleration on this machine
-----------------------------------
On the RTX 2050 test machine each PyTorch CPU-side op costs ~40-50 us
(measured), so an eager 0.5B decode step (~700 ops) needs ~300-400 ms of CPU
dispatch even though the GPU kernels take only ~10 ms -> ~3 tok/s.
To measure GPU work rather than CPU dispatch overhead, the runner uses a
persistent ``StaticCache`` plus a single captured CUDA graph for the decode
step (one graph replay per token, ~60-80 tok/s, token-for-token identical to
eager decoding).  Prefill remains an eager forward (with ``logits_to_keep=1``
so only the last position's logits are computed).  Set ``use_cuda_graph=False``
to fall back to eager dynamic-cache decoding.
"""

from __future__ import annotations

import inspect
import time
import warnings
from typing import List, Optional, Sequence

import torch

from .base import GenerationResult, TargetModel
from .gpu_utils import device_sync, is_cuda_device, peak_memory_mb, reset_peak_memory

DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def build_messages(
    context: str, query: str, system_prompt: Optional[str] = None
) -> List[dict]:
    """Build chat messages: context first, always-preserved query last."""
    messages: List[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    context = (context or "").strip()
    user_content = f"{context}\n\n{query}" if context else query
    messages.append({"role": "user", "content": user_content})
    return messages


class HuggingFaceCausalLM(TargetModel):
    """Target LLM backed by a HuggingFace ``AutoModelForCausalLM``."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str = "cuda",
        dtype: str = "float16",
        trust_remote_code: bool = False,
        use_cuda_graph: bool = True,
        max_cache_len: int = 4096,
        model=None,
        tokenizer=None,
    ) -> None:
        self.model_name = model_name
        self.name = model_name
        self.device = torch.device(device)
        self.dtype_name = dtype
        self.max_cache_len = int(max_cache_len)
        self._injected = tokenizer is not None and model is not None

        # CUDA-graph state
        self.use_cuda_graph = bool(use_cuda_graph) and is_cuda_device(self.device) and not self._injected
        self.graph_available = False
        self._graph = None
        self._static_cache = None
        self._static_ids = None
        self._static_pos = None
        self._static_out = None

        if self._injected:
            # Injection path for tests (no download).
            self.tokenizer = tokenizer
            self.model = model
            self._supports_logits_to_keep = False
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        if dtype not in DTYPE_MAP:
            raise ValueError(f"unsupported dtype {dtype!r}; choose from {sorted(DTYPE_MAP)}")
        torch_dtype = DTYPE_MAP[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

        try:
            params = inspect.signature(self.model.forward).parameters
            self._supports_logits_to_keep = "logits_to_keep" in params
        except (TypeError, ValueError):
            self._supports_logits_to_keep = False

        if self.use_cuda_graph:
            try:
                self._setup_cuda_graph()
            except Exception as exc:  # pragma: no cover - hardware specific
                warnings.warn(
                    f"CUDA graph decode disabled, falling back to eager decode: {type(exc).__name__}: {exc}"
                )
                self._graph = None
                self.graph_available = False

    # ------------------------------------------------------- CUDA graph setup
    @property
    def decode_backend(self) -> str:
        if self.graph_available and self._graph is not None:
            return "cuda_graph_static_cache"
        return "eager_dynamic_cache"

    def _model_forward(self, **kwargs):
        if self._supports_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        return self.model(**kwargs)

    def _reset_static_cache_positions(self) -> None:
        """Zero the StaticCache write cursor so a new prompt can be prefilled."""
        # cumulative_length may be an inference tensor (created during prefill
        # inside torch.inference_mode), so in-place updates require inference mode.
        with torch.inference_mode():
            for layer in self._static_cache.layers:
                if getattr(layer, "is_initialized", False):
                    layer.cumulative_length.zero_()

    def _setup_cuda_graph(self) -> None:
        """Initialise the persistent StaticCache and capture the decode-step graph.

        Done once after model load, outside any measured phase.
        """
        from transformers.cache_utils import StaticCache

        cache = StaticCache(config=self.model.config, max_cache_len=self.max_cache_len)
        dummy_ids = torch.tensor([[1, 2]], dtype=torch.long, device=self.device)
        dummy_pos = torch.arange(2, device=self.device)
        with torch.inference_mode():
            out = self._model_forward(
                input_ids=dummy_ids,
                past_key_values=cache,
                cache_position=dummy_pos,
                use_cache=True,
            )
            first_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

            # Warm up decode ops on a throwaway cache (does not touch `cache`).
            tmp_cache = StaticCache(config=self.model.config, max_cache_len=self.max_cache_len)
            self._model_forward(
                input_ids=dummy_ids,
                past_key_values=tmp_cache,
                cache_position=dummy_pos,
                use_cache=True,
            )
            static_ids = first_token.clone()
            static_pos = torch.tensor([2], dtype=torch.long, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._model_forward(
                        input_ids=static_ids,
                        past_key_values=tmp_cache,
                        cache_position=static_pos,
                        use_cache=True,
                    )
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            # Capture does not execute kernels, so `cache` cursor stays at 2.
            with torch.cuda.graph(graph):
                static_out = self._model_forward(
                    input_ids=static_ids,
                    past_key_values=cache,
                    cache_position=static_pos,
                    use_cache=True,
                )
            torch.cuda.synchronize()

        self._graph = graph
        self._static_cache = cache
        self._static_ids = static_ids
        self._static_pos = static_pos
        self._static_out = static_out
        self.graph_available = True
        self._reset_static_cache_positions()

    # ---------------------------------------------------------------- helpers
    @property
    def num_parameters(self) -> int:
        try:
            return sum(p.numel() for p in self.model.parameters())
        except Exception:
            return 0

    def format_prompt(
        self,
        context: str,
        query: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        messages = build_messages(context, query, system_prompt)
        template = getattr(self.tokenizer, "chat_template", None)
        if template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        # Fallback for tokenizers without a chat template
        parts = []
        if system_prompt:
            parts.append(f"System: {system_prompt}")
        user_content = f"{context.strip()}\n\n{query}" if (context or "").strip() else query
        parts.append(f"User: {user_content}")
        return "\n\n".join(parts) + "\n\nAssistant:"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"]
        if hasattr(ids, "ndim") and ids.ndim == 2:
            return int(ids.shape[1])
        return len(ids)

    def _eos_token_ids(self) -> set:
        ids = set()
        gen_cfg = getattr(self.model, "generation_config", None)
        eos = getattr(gen_cfg, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, Sequence):
            ids.update(int(x) for x in eos if x is not None)
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            ids.add(tok_eos)
        return ids

    def _select_next_token(
        self,
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        """Return next-token ids with shape (batch=1, 1)."""
        if not do_sample:
            return torch.argmax(logits, dim=-1, keepdim=True)
        if temperature <= 0:
            raise ValueError("temperature must be > 0 when do_sample=True")
        scaled = logits / temperature
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative - sorted_probs > top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            sampled = torch.multinomial(sorted_probs, num_samples=1)
            return torch.gather(sorted_indices, -1, sampled)
        return torch.multinomial(probs, num_samples=1)

    # --------------------------------------------------------------- generate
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
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")

        prompt = self.format_prompt(context, query, system_prompt)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])

        use_graph = (
            self.graph_available
            and self._graph is not None
            and prompt_tokens + max_new_tokens <= self.max_cache_len
        )
        eos_ids = self._eos_token_ids()
        reset_peak_memory(self.device)

        # ---- prefill ----
        device_sync(self.device)
        s0 = meter.snapshot() if meter is not None else None
        t0 = time.perf_counter()
        with torch.inference_mode():
            if use_graph:
                self._reset_static_cache_positions()
                cache_position = torch.arange(prompt_tokens, device=self.device)
                out = self._model_forward(
                    input_ids=input_ids,
                    past_key_values=self._static_cache,
                    cache_position=cache_position,
                    use_cache=True,
                )
            else:
                out = self._model_forward(input_ids=input_ids, use_cache=True)
            logits = out.logits[:, -1, :]
            next_token = self._select_next_token(logits, do_sample, temperature, top_p)
        device_sync(self.device)
        t1 = time.perf_counter()
        s1 = meter.snapshot() if meter is not None else None

        generated_ids: List[int] = [int(next_token.item())]
        finish_reason = "length"
        if generated_ids[-1] in eos_ids:
            finish_reason = "eos"

        # ---- decode ----
        t2 = time.perf_counter()
        if finish_reason != "eos" and max_new_tokens > 1:
            if use_graph:
                cur = next_token
                with torch.inference_mode():
                    while len(generated_ids) < max_new_tokens:
                        self._static_ids.copy_(cur)
                        self._static_pos.fill_(prompt_tokens + len(generated_ids) - 1)
                        self._graph.replay()
                        logits = self._static_out.logits[:, -1, :]
                        cur = self._select_next_token(logits, do_sample, temperature, top_p)
                        generated_ids.append(int(cur.item()))
                        if generated_ids[-1] in eos_ids:
                            finish_reason = "eos"
                            break
            else:
                past = out.past_key_values
                next_input = next_token
                with torch.inference_mode():
                    while len(generated_ids) < max_new_tokens:
                        out = self._model_forward(
                            input_ids=next_input, past_key_values=past, use_cache=True
                        )
                        past = out.past_key_values
                        logits = out.logits[:, -1, :]
                        next_token = self._select_next_token(logits, do_sample, temperature, top_p)
                        generated_ids.append(int(next_token.item()))
                        next_input = next_token
                        if generated_ids[-1] in eos_ids:
                            finish_reason = "eos"
                            break
        device_sync(self.device)
        t3 = time.perf_counter()
        s2 = meter.snapshot() if meter is not None else None

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        prefill_energy_gpu = decode_energy_gpu = target_energy_gpu = None
        prefill_energy_cpu = decode_energy_cpu = None
        temp_start = temp_end = None
        gpu_backend = ""
        if meter is not None and s0 is not None and s1 is not None and s2 is not None:
            pre_phase = s1.delta(s0)
            dec_phase = s2.delta(s1)
            prefill_energy_gpu = pre_phase.gpu_joule
            decode_energy_gpu = dec_phase.gpu_joule
            prefill_energy_cpu = pre_phase.cpu_joule
            decode_energy_cpu = dec_phase.cpu_joule
            if prefill_energy_gpu is not None or decode_energy_gpu is not None:
                target_energy_gpu = (prefill_energy_gpu or 0.0) + (decode_energy_gpu or 0.0)
            temp_start = s0.gpu_temp_c
            temp_end = s2.gpu_temp_c
            gpu_backend = getattr(meter, "gpu_backend_name", "")

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            output_tokens=len(generated_ids),
            prefill_latency_s=t1 - t0,
            decode_latency_s=t3 - t2,
            e2e_latency_s=t3 - t0,
            prefill_energy_gpu_j=prefill_energy_gpu,
            decode_energy_gpu_j=decode_energy_gpu,
            target_energy_gpu_j=target_energy_gpu,
            prefill_energy_cpu_j=prefill_energy_cpu,
            decode_energy_cpu_j=decode_energy_cpu,
            peak_gpu_mem_mb=peak_memory_mb(self.device),
            gpu_temp_start_c=temp_start,
            gpu_temp_end_c=temp_end,
            gpu_backend=gpu_backend,
            finish_reason=finish_reason,
            model_name=self.model_name,
            decode_mode=("cuda_graph_static_cache" if use_graph else "eager_dynamic_cache"),
        )
