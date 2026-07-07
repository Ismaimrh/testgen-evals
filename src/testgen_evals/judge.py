"""LLM-as-judge with parallel adjudication.

The judge answers one question per test in v0.1: *are the test's
preconditions grounded in the requirement it claims to cover, or
hallucinated?*

Design:
- ``Judge`` is a minimal async protocol — one item in, raw text out — so
  backends are trivially pluggable (Anthropic, any OpenAI-compatible proxy,
  Vertex, a corporate gateway, a mock).
- ``adjudicate`` owns concurrency (semaphore), retries with exponential
  backoff, order preservation, and never-raise semantics: a failed item
  yields a verdict with ``error`` set, it does not kill the batch. This is
  the generalized form of turning a 31-minute sequential adjudication loop
  into a bounded-concurrency parallel one.
- ``parse_verdict`` survives fenced ```json blocks and leading/trailing
  prose — real models decorate their JSON.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from .models import JudgeVerdict, Requirement, TestCase

PRECONDITION_PROMPT = """\
You are auditing an automatically generated test case against the requirement it claims to verify.

REQUIREMENT:
{requirement}

TEST CASE:
{test}

TEST PRECONDITIONS:
{preconditions}

Question: are the preconditions (and any setup assumptions embedded in the test) grounded in the requirement, or do they introduce facts, states, or constraints that the requirement does not support?

Respond with ONLY a JSON object, no prose, no markdown fences:
{{"verdict": "grounded" or "hallucinated", "confidence": 0.0-1.0, "rationale": "one sentence"}}
"""


@dataclass(slots=True)
class JudgeItem:
    item_id: str
    prompt: str


class Judge(Protocol):
    name: str

    async def complete(self, prompt: str) -> str: ...


# ------------------------------------------------------------ verdict parse

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_verdict(item_id: str, raw: str) -> JudgeVerdict:
    """Extract the JSON verdict from raw model output, tolerating decoration."""
    candidates = _FENCE_RE.findall(raw) or [raw]
    for cand in candidates:
        start = cand.find("{")
        if start == -1:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand[start:])
        except json.JSONDecodeError:
            continue
        verdict = str(obj.get("verdict", "")).strip().lower()
        if verdict:
            return JudgeVerdict(
                item_id=item_id,
                verdict=verdict,
                confidence=float(obj.get("confidence", 0.0) or 0.0),
                rationale=str(obj.get("rationale", "")),
                raw=raw,
            )
    return JudgeVerdict(item_id=item_id, verdict="", raw=raw, error="unparseable judge output")


# --------------------------------------------------------------- backends


class MockJudge:
    """Deterministic judge for tests and dry runs.

    ``rules`` maps item_id -> raw response; unknown ids get ``default``.
    ``latency`` simulates model time (drives concurrency tests).
    """

    name = "mock"

    def __init__(self, rules: dict[str, str] | None = None, default: str = "", latency: float = 0.0):
        self.rules = rules or {}
        self.default = default or '{"verdict": "grounded", "confidence": 0.9, "rationale": "ok"}'
        self.latency = latency
        self.max_in_flight = 0
        self._in_flight = 0

    async def complete(self, prompt_or_id: str) -> str:
        self._in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            if self.latency:
                await asyncio.sleep(self.latency)
            for key, resp in self.rules.items():
                if key in prompt_or_id:
                    return resp
            return self.default
        finally:
            self._in_flight -= 1


class AnthropicJudge:
    """Anthropic Messages API over plain httpx (no SDK dependency)."""

    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None, max_tokens: int = 300):
        import httpx  # lazy

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        self._client = httpx.AsyncClient(
            base_url="https://api.anthropic.com",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            timeout=60.0,
        )
        self.model = model
        self.max_tokens = max_tokens

    async def complete(self, prompt: str) -> str:
        resp = await self._client.post(
            "/v1/messages",
            json={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []))


class OpenAICompatibleJudge:
    """Any /v1/chat/completions endpoint — OpenAI, Mistral, vLLM, corporate proxies."""

    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, api_key: str | None = None, max_tokens: int = 300):
        import httpx  # lazy

        headers = {}
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=60.0)
        self.model = model
        self.max_tokens = max_tokens

    async def complete(self, prompt: str) -> str:
        resp = await self._client.post(
            "/v1/chat/completions",
            json={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


# ------------------------------------------------------------- adjudication


async def adjudicate(
    judge: Judge,
    items: Sequence[JudgeItem],
    concurrency: int = 8,
    retries: int = 3,
    base_delay: float = 0.5,
) -> list[JudgeVerdict]:
    """Judge all items with bounded concurrency. Order-preserving, never raises."""
    sem = asyncio.Semaphore(concurrency)

    async def one(item: JudgeItem) -> JudgeVerdict:
        async with sem:
            last_exc: Exception | None = None
            for attempt in range(retries + 1):
                try:
                    raw = await judge.complete(item.prompt)
                    return parse_verdict(item.item_id, raw)
                except Exception as exc:  # noqa: BLE001 — captured into the verdict
                    last_exc = exc
                    if attempt < retries:
                        delay = base_delay * (2**attempt) * (1 + random.random() * 0.25)
                        await asyncio.sleep(delay)
            return JudgeVerdict(
                item_id=item.item_id,
                verdict="",
                error=f"{type(last_exc).__name__}: {last_exc}",
            )

    return list(await asyncio.gather(*(one(it) for it in items)))


def build_precondition_items(
    requirements: Sequence[Requirement], tests: Sequence[TestCase]
) -> list[JudgeItem]:
    """One judge item per test, against the requirement(s) it declares to cover."""
    req_by_id = {r.id: r for r in requirements}
    items = []
    for tc in tests:
        refs = [req_by_id[c] for c in tc.covers if c in req_by_id]
        req_text = "\n---\n".join(r.text for r in refs) if refs else "(no declared requirement)"
        items.append(
            JudgeItem(
                item_id=tc.id,
                prompt=PRECONDITION_PROMPT.format(
                    requirement=req_text,
                    test=tc.text,
                    preconditions=tc.preconditions or "(none stated)",
                ),
            )
        )
    return items
