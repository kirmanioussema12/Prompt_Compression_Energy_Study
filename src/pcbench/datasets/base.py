"""Canonical prompt-sample contract and JSONL helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, List, Union


@dataclass
class PromptSample:
    """One benchmark example.

    ``context`` is the compressible part of the prompt; ``query`` is the task
    question / instruction that every compressor must preserve verbatim.
    """

    sample_id: str
    dataset: str
    task: str
    context: str
    query: str
    gold: str
    metric: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PromptSample":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def _plain(obj):
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return obj


def save_samples_jsonl(samples: Iterable[Union[PromptSample, dict]], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            record = _plain(sample)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_samples_jsonl(path: Union[str, Path]) -> List[PromptSample]:
    samples: List[PromptSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                samples.append(PromptSample.from_dict(json.loads(line)))
    return samples
