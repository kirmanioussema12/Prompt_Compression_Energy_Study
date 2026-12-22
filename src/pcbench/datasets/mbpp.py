"""MBPP (sanitized) -> PromptSample list with 3 fixed train exemplars as context."""

from __future__ import annotations

import ast
import re
import textwrap
from typing import List

from .base import PromptSample


def extract_function_signature(code: str) -> str:
    """Return the first top-level function signature, e.g. ``def add(a, b):``.

    MBPP sanitized prompts usually omit the required function name, while the
    hidden test assertions call it by name.  Exposing only the signature in the
    query makes automated Pass@1 evaluation well-defined without leaking the
    reference implementation.
    """
    source = str(code or "")
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        match = re.search(
            r"(?m)^\s*(def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*(?:->[^:]+)?\s*:)",
            source,
        )
        return match.group(1).strip() if match else ""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = ast.unparse(node.args)
            ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            return f"def {node.name}({args}){ret}:"
    return ""


def format_mbpp_examples(rows) -> str:
    blocks = []
    for row in rows:
        code = str(row["code"]).strip()
        blocks.append(
            f"Problem: {str(row['prompt']).strip()}\n"
            f"Solution:\n```python\n{code}\n```"
        )
    return "\n\n".join(blocks)


def build_mbpp_samples(
    test_dataset,
    train_dataset,
    n_samples: int = 30,
    n_shot: int = 3,
    seed: int = 42,
) -> List[PromptSample]:
    exemplar_ds = train_dataset.shuffle(seed=seed)
    n_ex = min(n_shot, len(exemplar_ds))
    exemplars = [exemplar_ds[j] for j in range(n_ex)]
    context = format_mbpp_examples(exemplars)
    exemplar_ids = [int(ex["task_id"]) for ex in exemplars]

    shuffled = test_dataset.shuffle(seed=seed)
    n = min(n_samples, len(shuffled))
    samples: List[PromptSample] = []
    for i in range(n):
        row = shuffled[i]
        prompt = str(row["prompt"]).strip()
        signature = extract_function_signature(row["code"])
        query = f"Problem: {prompt}\n"
        if signature:
            query += f"Required function signature:\n```python\n{signature}\n```\n"
        query += (
            "Write a complete Python function that solves this problem using "
            "exactly that signature. Return only the code in a ```python``` block."
        )
        metadata = {
            "task_id": int(row["task_id"]),
            "source_file": row.get("source_file", ""),
            "test_list": list(row.get("test_list", []) or []),
            "test_imports": list(row.get("test_imports", []) or []),
            "required_signature": signature,
            "n_shot": n_ex,
            "exemplar_task_ids": exemplar_ids,
            "seed": seed,
            "shuffled_index": i,
        }
        samples.append(
            PromptSample(
                sample_id=f"mbpp_test_{int(row['task_id'])}",
                dataset="mbpp",
                task="code_generation",
                context=context,
                query=query,
                gold=str(row["code"]).strip(),
                metric="pass@1",
                metadata=metadata,
            )
        )
    return samples
