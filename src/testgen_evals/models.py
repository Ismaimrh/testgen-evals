"""Core data model.

Everything downstream (metrics, judging, stats, reporting) works on these
three shapes. Inputs are JSONL; unknown fields are preserved in ``extra``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(slots=True)
class Requirement:
    id: str
    text: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TestCase:
    id: str
    text: str  # title + steps + expected, flattened
    preconditions: str = ""
    covers: list[str] = field(default_factory=list)  # declared requirement ids
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class JudgeVerdict:
    """One judge decision about one item (e.g. a test's preconditions)."""

    item_id: str
    verdict: str  # e.g. "grounded" | "hallucinated"
    confidence: float = 0.0
    rationale: str = ""
    raw: str = ""  # raw model output, kept for audit
    error: str = ""  # non-empty if adjudication failed after retries


def _flatten_test(obj: dict) -> str:
    parts = [obj.get("title", ""), obj.get("text", "")]
    steps = obj.get("steps") or []
    if isinstance(steps, list):
        parts.extend(str(s) for s in steps)
    parts.append(obj.get("expected", ""))
    return " ".join(p.strip() for p in parts if p and str(p).strip())


_REQ_KEYS = {"id", "text"}
_TC_KEYS = {"id", "text", "title", "steps", "expected", "preconditions", "covers"}


def load_requirements(path: str | Path) -> list[Requirement]:
    out = []
    for obj in _read_jsonl(path):
        out.append(
            Requirement(
                id=str(obj["id"]),
                text=str(obj.get("text", "")),
                extra={k: v for k, v in obj.items() if k not in _REQ_KEYS},
            )
        )
    _ensure_unique_ids(out, path)
    return out


def load_tests(path: str | Path) -> list[TestCase]:
    out = []
    for obj in _read_jsonl(path):
        out.append(
            TestCase(
                id=str(obj["id"]),
                text=_flatten_test(obj),
                preconditions=str(obj.get("preconditions", "")),
                covers=[str(c) for c in (obj.get("covers") or [])],
                extra={k: v for k, v in obj.items() if k not in _TC_KEYS},
            )
        )
    _ensure_unique_ids(out, path)
    return out


def _read_jsonl(path: str | Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def _ensure_unique_ids(items, path) -> None:
    seen: set[str] = set()
    for it in items:
        if it.id in seen:
            raise ValueError(f"{path}: duplicate id '{it.id}'")
        seen.add(it.id)
