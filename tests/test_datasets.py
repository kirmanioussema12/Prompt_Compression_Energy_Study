"""Unit tests for dataset builders and JSONL round-trip (no downloads)."""

from __future__ import annotations

import random

from pcbench.datasets import (
    PromptSample,
    build_gsm8k_samples,
    build_govreport_samples,
    build_hotpotqa_samples,
    build_mbpp_samples,
    extract_gsm8k_answer,
    format_hotpot_context,
    load_samples_jsonl,
    save_samples_jsonl,
)
from pcbench.datasets.mbpp import extract_function_signature


class FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]

    def shuffle(self, seed=42):
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return FakeDataset(rows)


def test_hotpot_context_and_sample():
    row = {
        "id": "abc",
        "question": "Where?",
        "answer": "Paris",
        "type": "bridge",
        "level": "easy",
        "supporting_facts": {"title": ["A"], "sent_id": [0]},
        "context": {
            "title": ["A", "B"],
            "sentences": [["Paris is in France.", "Second."], ["Other."]],
        },
    }
    ds = FakeDataset([row])
    assert format_hotpot_context(row["context"]) == "A: Paris is in France. Second.\n\nB: Other."
    samples = build_hotpotqa_samples(ds, n_samples=1, seed=42)
    assert len(samples) == 1
    s = samples[0]
    assert s.sample_id == "hotpotqa_val_000"
    assert s.gold == "Paris" and s.metric == "f1"
    assert "Question: Where?" in s.query and "short final answer" in s.query
    assert s.metadata["n_paragraphs"] == 2
    assert s.metadata["supporting_facts"]["title"] == ["A"]


def test_gsm8k_extract_and_few_shot_context():
    assert extract_gsm8k_answer("some work\n#### 1,234") == "1,234"
    assert extract_gsm8k_answer("42") == "42"
    train = FakeDataset(
        [{"question": f"TQ{i}", "answer": f"reasoning {i}\n#### {i}"} for i in range(10)]
    )
    test = FakeDataset([{"question": "What is 2+2?", "answer": "2+2=4\n#### 4"}])
    samples = build_gsm8k_samples(test, train, n_samples=1, n_shot=3, seed=42)
    s = samples[0]
    assert s.gold == "4"
    assert s.metric == "accuracy"
    assert s.metadata["n_shot"] == 3
    assert s.context.count("Question: TQ") == 3
    assert "Question: What is 2+2?\nAnswer:" in s.query
    # deterministic given seed
    again = build_gsm8k_samples(test, train, n_samples=1, n_shot=3, seed=42)[0]
    assert again.context == s.context


def test_mbpp_context_and_metadata():
    train = FakeDataset(
        [{"task_id": 1, "prompt": "add", "code": "def add(a,b):\n    return a+b"}]
    )
    test = FakeDataset(
        [
            {
                "task_id": 99,
                "prompt": "double it",
                "code": "def d(x):\n    return 2*x",
                "test_list": ["assert d(2) == 4"],
                "test_imports": [],
                "source_file": "file.ipynb",
            }
        ]
    )
    s = build_mbpp_samples(test, train, n_samples=1, n_shot=1, seed=42)[0]
    assert s.sample_id == "mbpp_test_99"
    assert s.metadata["task_id"] == 99
    assert s.metadata["test_list"] == ["assert d(2) == 4"]
    assert "Problem: double it" in s.query
    assert s.metadata["required_signature"] == "def d(x):"
    assert "def d(x):" in s.query
    assert extract_function_signature("x = 1\ndef foo(a, b=2) -> int:\n    return a + b\n") == "def foo(a, b=2) -> int:"
    assert "```python\ndef add(a,b):" in s.context
    assert s.gold == "def d(x):\n    return 2*x"


def test_govreport_token_filter_and_count():
    rows = [
        {"report": "short text", "summary": "s"},
        {"report": " ".join(["word"] * 30), "summary": "summary here"},
        {"report": " ".join(["word"] * 60), "summary": "s2"},
        {"report": " ".join(["word"] * 10), "summary": "s3"},
    ]
    ds = FakeDataset(rows)
    samples = build_govreport_samples(
        ds, lambda text: len(text.split()), n_samples=1, seed=42, min_tokens=20, max_tokens=40
    )
    assert len(samples) == 1
    s = samples[0]
    assert len(s.context.split()) == 30
    assert s.query == "Summarize the following report:"
    assert s.metric == "rougeL"
    assert s.metadata["report_tokens"] == 30
    assert s.gold == "summary here"


def test_jsonl_roundtrip(tmp_path):
    sample = PromptSample(
        sample_id="x", dataset="d", task="t", context="c", query="q", gold="g", metric="m",
        metadata={"token_counts": {"context": 1}},
    )
    path = save_samples_jsonl([sample], tmp_path / "sub" / "samples.jsonl")
    loaded = load_samples_jsonl(path)
    assert loaded == [sample]
