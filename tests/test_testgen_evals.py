import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from testgen_evals.embeddings import HashingEmbeddings, auto_provider
from testgen_evals.judge import (
    JudgeItem,
    MockJudge,
    adjudicate,
    build_precondition_items,
    parse_verdict,
)
from testgen_evals.models import load_requirements, load_tests
from testgen_evals.runner import RunConfig, run_eval, write_report
from testgen_evals.similarity import coverage, redundancy, traceability
from testgen_evals.stats import bootstrap_mean_ci, calibrate_judge, calibrate_threshold, cohens_kappa

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def data():
    reqs = load_requirements(FIXTURES / "requirements.jsonl")
    tests = load_tests(FIXTURES / "tests.jsonl")
    return reqs, tests


@pytest.fixture(scope="module")
def embedded(data):
    reqs, tests = data
    provider = HashingEmbeddings()
    return provider.embed([r.text for r in reqs]), provider.embed([t.text for t in tests])


# ------------------------------------------------------------------ models


def test_load_and_flatten(data):
    reqs, tests = data
    assert len(reqs) == 6 and len(tests) == 8
    tc = next(t for t in tests if t.id == "TC-101")
    assert "50 km/h" in tc.text and "time-to-collision" in tc.text
    assert tc.covers == ["REQ-AEB-001"]


# -------------------------------------------------------------- embeddings


def test_hashing_deterministic_and_normalized():
    e = HashingEmbeddings()
    a = e.embed(["emergency braking", "emergency braking", "pedestrian detection"])
    assert np.allclose(a[0], a[1])
    assert not np.allclose(a[0], a[2])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)


def test_auto_provider_falls_back_to_hashing():
    provider = auto_provider(["vertex", "sentence-transformers", "hashing"])
    # In a clean CI environment neither vertex nor s-t is available.
    assert provider.embed(["x"]).shape[0] == 1


# ----------------------------------------------------------------- metrics


def test_coverage_flags_untested_requirement(data, embedded):
    reqs, tests = data
    req_emb, test_emb = embedded
    cov = coverage(reqs, tests, req_emb, test_emb, threshold=0.58)
    uncovered_ids = {u["req_id"] for u in cov.uncovered}
    # REQ-AEB-006 (trailer) has no test at all in the fixture.
    assert "REQ-AEB-006" in uncovered_ids
    assert 0.0 < cov.coverage_rate < 1.0


def test_redundancy_finds_planted_duplicate(data, embedded):
    _, tests = data
    _, test_emb = embedded
    red = redundancy(tests, test_emb, threshold=0.55)
    # TC-101 and TC-102 are the planted near-duplicates.
    assert any({"TC-101", "TC-102"} <= set(g) for g in red.groups)
    assert 0.0 < red.redundancy_rate <= 1.0


def test_traceability_flags_mistrace(data, embedded):
    reqs, tests = data
    req_emb, test_emb = embedded
    trace = traceability(reqs, tests, req_emb, test_emb, threshold=0.45)
    # TC-108 (infotainment volume) declares REQ-AEB-005 (logging): suspect.
    assert any(s["test_id"] == "TC-108" for s in trace.suspect)
    assert trace.declared_precision < 1.0


# ------------------------------------------------------------------- judge


def test_parse_verdict_tolerates_fences_and_prose():
    raw = 'Sure! Here is the analysis:\n```json\n{"verdict": "Hallucinated", "confidence": 0.8, "rationale": "sport mode not in requirement"}\n```\nHope this helps.'
    v = parse_verdict("TC-105", raw)
    assert v.verdict == "hallucinated" and v.confidence == 0.8 and not v.error


def test_parse_verdict_unparseable():
    v = parse_verdict("x", "I cannot answer that.")
    assert v.error and not v.verdict


def test_adjudicate_parallel_bounded_and_ordered():
    items = [JudgeItem(item_id=f"T{i}", prompt=f"T{i}") for i in range(20)]
    judge = MockJudge(latency=0.02)
    verdicts = asyncio.run(adjudicate(judge, items, concurrency=5, retries=0))
    assert [v.item_id for v in verdicts] == [f"T{i}" for i in range(20)]
    assert judge.max_in_flight <= 5
    assert judge.max_in_flight > 1  # actually parallel


def test_adjudicate_never_raises():
    class ExplodingJudge:
        name = "boom"

        async def complete(self, prompt: str) -> str:
            raise ConnectionError("proxy says no")

    items = [JudgeItem(item_id="T1", prompt="p")]
    verdicts = asyncio.run(adjudicate(ExplodingJudge(), items, retries=1, base_delay=0.0))
    assert verdicts[0].error.startswith("ConnectionError")


# ------------------------------------------------------------------- stats


def test_bootstrap_ci_sane():
    ci = bootstrap_mean_ci([1, 1, 1, 0, 0], n_resamples=500)
    assert ci.lower <= ci.point <= ci.upper
    assert ci.point == pytest.approx(0.6)


def test_cohens_kappa_bounds():
    assert cohens_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    balanced_disagree = cohens_kappa(["a", "a", "b", "b"], ["b", "b", "a", "a"])
    assert balanced_disagree < 0  # worse than chance


def test_calibrate_judge_confusion():
    human = {"t1": "grounded", "t2": "hallucinated", "t3": "grounded"}
    judged = {"t1": "grounded", "t2": "grounded", "t3": "grounded"}
    cal = calibrate_judge(human, judged)
    assert cal.n == 3 and cal.accuracy == pytest.approx(2 / 3)
    assert cal.confusion["hallucinated"]["grounded"] == 1


def test_calibrate_threshold_picks_separator():
    sims = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0, 0]
    best = calibrate_threshold(sims, labels)
    assert best["f1"] == 1.0 and 0.3 < best["threshold"] <= 0.7


# ------------------------------------------------------------------ runner


def test_run_eval_end_to_end(tmp_path, data):
    reqs, tests = data
    hallucinated = '{"verdict": "hallucinated", "confidence": 0.9, "rationale": "ungrounded setup"}'
    judge = MockJudge(rules={"Sport mode": hallucinated, "low-beam headlights": hallucinated})
    human = {
        "TC-101": "grounded", "TC-102": "grounded", "TC-103": "grounded",
        "TC-104": "grounded", "TC-105": "hallucinated", "TC-106": "grounded",
        "TC-107": "hallucinated", "TC-108": "grounded",
    }
    report = run_eval(
        reqs, tests, HashingEmbeddings(),
        RunConfig(coverage_threshold=0.58, redundancy_threshold=0.55, trace_threshold=0.45),
        judge=judge, human_labels=human,
    )
    assert report["coverage"]["rate"]["n"] == 6
    hallucinated_ids = {h["test_id"] for h in report["preconditions"]["hallucinated"]}
    assert hallucinated_ids == {"TC-105", "TC-107"}
    cal = report["preconditions"]["calibration"]
    assert cal["accuracy"] == 1.0 and cal["kappa"] == 1.0

    path = write_report(report, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["meta"]["n_tests"] == 8
    assert (tmp_path / "summary.md").exists()


def test_judge_items_include_requirement_text(data):
    reqs, tests = data
    items = build_precondition_items(reqs, tests)
    tc105 = next(i for i in items if i.item_id == "TC-105")
    assert "0.8 seconds" in tc105.prompt  # requirement text present
    assert "Sport mode" in tc105.prompt  # test preconditions present
