"""Unit tests for the manual prefill/decode HF runner (CPU fakes, no download)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pcbench.models import GenerationResult, HuggingFaceCausalLM, build_messages


class FakeTokenizer:
    def __init__(self, chat_template="fake-template"):
        self.chat_template = chat_template
        self.eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"{m['role']}: {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant:")
        return " | ".join(parts)

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        # one token per whitespace-separated word, starting at id 20
        n = len(text.split())
        ids = list(range(20, 20 + n)) or [20]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids, skip_special_tokens=True):
        special = {2, 99} if skip_special_tokens else set()
        return " ".join(f"tok{i}" for i in ids if i not in special)


class FakeModel:
    def __init__(self, next_tokens):
        self.next_tokens = list(next_tokens)
        self.calls = []
        self.generation_config = SimpleNamespace(eos_token_id=[2, 99])

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        self.calls.append(
            {
                "shape": tuple(input_ids.shape),
                "past": past_key_values,
                "use_cache": use_cache,
            }
        )
        token = self.next_tokens.pop(0)
        seq_len = input_ids.shape[1]
        logits = torch.full((1, seq_len, 16), -10.0)
        logits[0, -1, token] = 10.0
        past = 0 if past_key_values is None else past_key_values
        return SimpleNamespace(logits=logits, past_key_values=past + 1)

    def parameters(self):
        return iter([torch.zeros(10), torch.zeros(5)])


def make_runner(next_tokens, chat_template="fake-template"):
    tok = FakeTokenizer(chat_template=chat_template)
    model = FakeModel(next_tokens)
    return HuggingFaceCausalLM(model=model, tokenizer=tok, device="cpu", model_name="fake/model"), model, tok


def test_build_messages_keeps_query_last():
    msgs = build_messages("some context", "What is X?")
    assert msgs == [{"role": "user", "content": "some context\n\nWhat is X?"}]
    msgs = build_messages("", "Question only")
    assert msgs == [{"role": "user", "content": "Question only"}]
    msgs = build_messages("ctx", "q", system_prompt="be brief")
    assert msgs[0] == {"role": "system", "content": "be brief"}
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"].endswith("q")


def test_runner_generate_stops_on_eos_and_counts_tokens():
    runner, model, tok = make_runner([5, 6, 2, 7])
    res = runner.generate("ctx here", "question?", max_new_tokens=10)

    prompt = runner.format_prompt("ctx here", "question?")
    assert res.prompt_tokens == len(prompt.split())
    assert res.output_tokens == 3
    assert res.finish_reason == "eos"
    assert res.text == "tok5 tok6"
    assert res.model_name == "fake/model"
    assert res.prefill_latency_s >= 0
    assert res.decode_latency_s >= 0
    assert res.e2e_latency_s >= res.prefill_latency_s
    # prefill + 2 decode forwards, then stopped at EOS token
    assert len(model.calls) == 3
    assert model.calls[0]["shape"][1] == res.prompt_tokens
    assert model.calls[0]["past"] is None
    assert model.calls[1]["shape"] == (1, 1)
    assert model.calls[1]["past"] == 1
    assert model.calls[2]["past"] == 2
    # no meter supplied -> energy is None, not fabricated
    assert res.target_energy_gpu_j is None
    assert res.prefill_energy_gpu_j is None
    assert res.decode_tokens_per_s is not None


def test_runner_generate_respects_max_new_tokens():
    runner, model, _ = make_runner([5, 6, 7, 8])
    res = runner.generate("ctx", "q", max_new_tokens=2)
    assert res.output_tokens == 2
    assert res.finish_reason == "length"
    assert len(model.calls) == 2
    assert res.text == "tok5 tok6"


def test_runner_generate_single_token_has_no_decode_throughput():
    runner, model, _ = make_runner([5, 6])
    res = runner.generate("ctx", "q", max_new_tokens=1)
    assert res.output_tokens == 1
    assert res.finish_reason == "length"
    assert len(model.calls) == 1
    assert res.decode_tokens_per_s is None


def test_runner_first_token_eos():
    runner, model, _ = make_runner([2, 5])
    res = runner.generate("ctx", "q", max_new_tokens=5)
    assert res.output_tokens == 1
    assert res.finish_reason == "eos"
    assert res.text == ""
    assert len(model.calls) == 1


def test_runner_rejects_bad_args():
    runner, _, _ = make_runner([5, 6])
    with pytest.raises(ValueError):
        runner.generate("ctx", "q", max_new_tokens=0)
    with pytest.raises(ValueError):
        runner.generate("ctx", "q", max_new_tokens=5, do_sample=True, temperature=0.0)


def test_chat_template_fallback_and_token_count():
    runner, _, _ = make_runner([5], chat_template=None)
    prompt = runner.format_prompt("ctx body", "the question")
    assert "ctx body" in prompt and "the question" in prompt and prompt.endswith("Assistant:")
    assert runner.count_tokens("one two three") == 3
    assert runner.count_tokens("") == 0
    assert runner.num_parameters == 15


def test_generation_result_serialisation():
    r = GenerationResult(
        text="x", prompt_tokens=10, output_tokens=5,
        prefill_latency_s=0.2, decode_latency_s=0.8, e2e_latency_s=1.0,
    )
    assert r.decode_tokens_per_s == pytest.approx(5.0)
    assert r.prefill_tokens_per_s == pytest.approx(50.0)
    d = r.to_dict()
    assert d["prompt_tokens"] == 10 and d["output_tokens"] == 5
