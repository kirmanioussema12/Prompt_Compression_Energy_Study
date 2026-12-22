"""Unit tests for Selective Context selection/scoring (injected fake scorer)."""

from __future__ import annotations

from pcbench.compressors import SelectiveContextCompressor, create_compressor
from pcbench.compressors.selective_context import GPT2SelfInfoScorer


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return (text or "").split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class FakeScorer:
    """Assigns sentence scores by keyword for deterministic selection tests."""

    def score_sentences(self, sentences):
        return [
            10.0 if "IMPORTANT" in s else (5.0 if "medium" in s else 0.5)
            for s in sentences
        ]


CONTEXT = (
    "Boilerplate filler sentence about nothing at all. "
    "IMPORTANT fact that must survive the compression step. "
    "Another generic filler sentence with words. "
    "medium relevance detail appears here. "
    "Final low information filler sentence."
)


def test_selective_context_keeps_high_self_information():
    tok = WordTokenizer()
    comp = SelectiveContextCompressor(tokenizer=tok, scorer=FakeScorer())
    out = comp.compress(CONTEXT, "ignored query", 0.4)
    assert "IMPORTANT" in out
    n_orig = len(tok.encode(CONTEXT))
    n_out = len(tok.encode(out))
    assert abs(n_out / n_orig - 0.4) <= 0.1, (n_out, n_orig)
    # ratio 1.0 returns input unchanged; empty handled
    assert comp.compress(CONTEXT, "q", 1.0) == CONTEXT
    assert comp.compress("", "q", 0.5) == ""


def test_selective_context_single_sentence_truncates():
    tok = WordTokenizer()
    comp = SelectiveContextCompressor(tokenizer=tok, scorer=FakeScorer())
    ctx = " ".join(f"word{i}" for i in range(40)) + "."
    out = comp.compress(ctx, "q", 0.5)
    assert abs(len(tok.encode(out)) / len(tok.encode(ctx)) - 0.5) <= 0.05


def test_gpt2_scorer_maps_sentence_scores_with_fake_model(tokenizer=None):
    import torch

    class FakeTok:
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, **kw):
            # one token per 4 chars, with offsets
            offsets = []
            ids = []
            for i in range(0, len(text), 4):
                chunk = text[i : i + 4]
                offsets.append((i, i + len(chunk)))
                ids.append((ord(chunk[0]) % 7) + 1)
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offsets
            return out

    class FakeModel:
        config = type("Cfg", (), {"n_positions": 16})()

        def __call__(self, input_ids):
            seq = input_ids.shape[1]
            logits = torch.zeros(1, seq, 8)
            # make next token deterministic => low NLL for all
            return type("Out", (), {"logits": logits})()

    scorer = GPT2SelfInfoScorer(FakeModel(), FakeTok(), device="cpu")
    sents = ["abcd efgh.", "second sentence here."]
    scores = scorer.score_sentences(sents)
    assert len(scores) == 2 and all(s >= 0 for s in scores)


def test_factory_selective_context_with_injected_models_config():
    # no scorer injection via factory: verify the method class is exported/registered
    import pcbench.compressors as pkg

    assert "SelectiveContextCompressor" in pkg.__all__
    assert callable(pkg.create_compressor)
