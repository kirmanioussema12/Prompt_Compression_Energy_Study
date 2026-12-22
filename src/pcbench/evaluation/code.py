"""MBPP code extraction and subprocess-based test execution (Pass@1)."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n?(.*)$", re.IGNORECASE | re.DOTALL)
_CODE_START_RE = re.compile(r"(?m)^\s*(?:def |class |import |from )")


def extract_code(text: str) -> str:
    """Pull a Python solution out of a chatty LLM response."""
    if not text:
        return ""
    blocks = _FENCE_RE.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    # Truncated output with an opening fence but no closing fence
    m = _OPEN_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    m = _CODE_START_RE.search(text)
    if m:
        return text[m.start():].strip()
    return text.strip()


def run_mbpp_tests(
    code: str,
    test_list: List[str],
    test_imports: Optional[List[str]] = None,
    timeout_s: float = 5.0,
) -> Dict:
    """Run MBPP assertions against extracted code in an isolated subprocess."""
    tests = list(test_list or [])
    if not code or not code.strip():
        return {"passed": False, "num_tests": len(tests), "error": "empty code", "timed_out": False}
    if not tests:
        return {"passed": False, "num_tests": 0, "error": "no tests", "timed_out": False}

    lines = list(test_imports or []) + [code.rstrip(), ""] + tests + ["print('__MBPP_OK__')"]
    script = "\n".join(lines)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "solution.py"
        path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "num_tests": len(tests),
                "error": f"timeout after {timeout_s}s",
                "timed_out": True,
            }
    passed = proc.returncode == 0 and "__MBPP_OK__" in proc.stdout
    error = ""
    if not passed:
        stderr = (proc.stderr or "").strip()
        if stderr:
            error = stderr.splitlines()[-1][:300]
        else:
            error = f"exit code {proc.returncode}"
    return {"passed": bool(passed), "num_tests": len(tests), "error": error, "timed_out": False}


def evaluate_mbpp(
    prediction_text: str,
    test_list: List[str],
    test_imports: Optional[List[str]] = None,
    timeout_s: float = 5.0,
) -> Dict:
    code = extract_code(prediction_text)
    result = run_mbpp_tests(code, test_list, test_imports, timeout_s=timeout_s)
    result["code_chars"] = len(code)
    return result
