"""Unit tests for evaluation metrics on known examples."""

from __future__ import annotations

from pcbench.datasets import PromptSample
from pcbench.evaluation import (
    evaluate_math,
    evaluate_mbpp,
    evaluate_prediction,
    evaluate_qa,
    evaluate_summarization,
    exact_match,
    extract_code,
    extract_gsm8k_prediction,
    f1_score,
    numeric_equal,
    run_mbpp_tests,
)


def test_qa_em_and_f1():
    assert exact_match("The Paris.", "Paris") == 1.0
    assert exact_match("Paris, France", "Paris") == 0.0
    assert f1_score("Paris France", "Paris") == 2 / 3
    assert f1_score("", "") == 1.0
    assert f1_score("something", "") == 0.0
    r = evaluate_qa("Kurt Weill", "Kurt Julian Weill")
    assert 0.0 < r["f1"] < 1.0
    assert r["exact_match"] == 0.0
    assert evaluate_qa("yes", "Yes")["exact_match"] == 1.0


def test_gsm8k_extraction_and_match():
    assert extract_gsm8k_prediction("work work\n#### 72") == "72"
    assert extract_gsm8k_prediction("So the answer is 1,205.") == "1205"
    assert extract_gsm8k_prediction(r"Therefore \boxed{18}.") == "18"
    assert extract_gsm8k_prediction("Nothing numeric here") is None
    assert numeric_equal("72.0", "72")
    assert not numeric_equal("72", "73")
    assert evaluate_math("#### 109", "109")["accuracy"] == 1.0
    assert evaluate_math("###", "109")["accuracy"] == 0.0


def test_code_extraction():
    assert extract_code("```python\ndef f():\n    return 1\n```") == "def f():\n    return 1"
    assert extract_code("Here:\n```\ndef g():\n    return 2\n```\nbye") == "def g():\n    return 2"
    raw = "def h(x):\n    return x + 1"
    assert extract_code("Some text\n" + raw) == raw
    assert extract_code("") == ""


def test_mbpp_subprocess_pass_fail_and_timeout():
    good = run_mbpp_tests("def add(a, b):\n    return a + b", ["assert add(2, 3) == 5"])
    assert good["passed"] is True and good["num_tests"] == 1 and good["error"] == ""

    bad = run_mbpp_tests("def add(a, b):\n    return a - b", ["assert add(2, 3) == 5"])
    assert bad["passed"] is False and "AssertionError" in bad["error"]

    syntax = run_mbpp_tests("def add(a, b)\n    return a + b", ["assert add(2, 3) == 5"])
    assert syntax["passed"] is False and syntax["error"] != ""

    empty = run_mbpp_tests("", ["assert True"])
    assert empty["passed"] is False and empty["error"] == "empty code"

    loop = run_mbpp_tests(
        "def spin():\n    while True:\n        pass", ["spin()"], timeout_s=1.0
    )
    assert loop["passed"] is False and loop["timed_out"] is True

    # imports support
    imp = run_mbpp_tests(
        "def root(x):\n    return math.sqrt(x)", ["assert root(9) == 3"], test_imports=["import math"]
    )
    assert imp["passed"] is True


def test_mbpp_evaluate_extracts_from_fence():
    r = evaluate_mbpp(
        "Sure!\n```python\ndef square(x):\n    return x*x\n```",
        ["assert square(3) == 9"],
    )
    assert r["passed"] is True and r["code_chars"] > 0


def test_summarization_rouge():
    perfect = evaluate_summarization("The cat sat on the mat.", "The cat sat on the mat.")
    assert perfect["rouge1"] == 1.0 and perfect["rougeL"] == 1.0
    disjoint = evaluate_summarization("alpha beta", "gamma delta")
    assert disjoint["rouge1"] == 0.0 and disjoint["rougeL"] == 0.0
    assert evaluate_summarization("", "reference")["rougeL"] == 0.0


def test_dispatcher_on_prompt_samples():
    def sample(ds, gold, meta=None):
        return PromptSample(
            sample_id="s", dataset=ds, task="t", context="c", query="q", gold=gold, metric="m",
            metadata=meta or {},
        )

    r = evaluate_prediction("Paris", sample("hotpotqa", "Paris"))
    assert r["quality_metric"] == "f1" and r["quality_score"] == 1.0

    r = evaluate_prediction("Answer: 42", sample("gsm8k", "42"))
    assert r["quality_metric"] == "accuracy" and r["quality_score"] == 1.0

    r = evaluate_prediction(
        "```python\ndef add(a, b):\n    return a + b\n```",
        sample("mbpp", "def add(a,b): return a+b", {"test_list": ["assert add(1, 2) == 3"]}),
    )
    assert r["quality_metric"] == "pass@1" and r["quality_score"] == 1.0

    r = evaluate_prediction("The cat sat on the mat.", sample("govreport", "The cat sat on the mat."))
    assert r["quality_metric"] == "rougeL" and r["quality_score"] == 1.0
