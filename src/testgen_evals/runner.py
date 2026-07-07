"""End-to-end evaluation run: metrics + optional judging + stats -> report dict."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .embeddings import EmbeddingProvider
from .judge import Judge, adjudicate, build_precondition_items
from .models import Requirement, TestCase
from .similarity import coverage, redundancy, traceability
from .stats import bootstrap_mean_ci, calibrate_judge


@dataclass(slots=True)
class RunConfig:
    coverage_threshold: float = 0.55
    redundancy_threshold: float = 0.85
    trace_threshold: float = 0.55
    judge_concurrency: int = 8
    judge_retries: int = 3


def run_eval(
    requirements: list[Requirement],
    tests: list[TestCase],
    provider: EmbeddingProvider,
    config: RunConfig | None = None,
    judge: Judge | None = None,
    human_labels: dict[str, str] | None = None,
) -> dict:
    """Compute all metrics. Judging runs only if a judge is provided."""
    config = config or RunConfig()
    req_emb = provider.embed([r.text for r in requirements])
    test_emb = provider.embed([t.text for t in tests])

    cov = coverage(requirements, tests, req_emb, test_emb, config.coverage_threshold)
    red = redundancy(tests, test_emb, config.redundancy_threshold)
    trace = traceability(requirements, tests, req_emb, test_emb, config.trace_threshold)

    report: dict = {
        "meta": {
            "embedding_provider": provider.name,
            "n_requirements": len(requirements),
            "n_tests": len(tests),
            "config": asdict(config),
        },
        "coverage": {
            "rate": bootstrap_mean_ci(cov.per_requirement_hits).as_dict(),
            "uncovered": cov.uncovered,
            "covered": cov.covered,
        },
        "redundancy": {
            "rate": round(red.redundancy_rate, 4),
            "groups": red.groups,
            "pairs": red.pairs,
        },
        "traceability": {
            "declared_precision": round(trace.declared_precision, 4),
            "suspect_links": trace.suspect,
            "missing_links": trace.missing[:50],
            "unknown_refs": trace.unknown_refs,
        },
    }

    if judge is not None:
        items = build_precondition_items(requirements, tests)
        verdicts = asyncio.run(
            adjudicate(judge, items, config.judge_concurrency, config.judge_retries)
        )
        hallucinated = [v for v in verdicts if v.verdict == "hallucinated"]
        errors = [v for v in verdicts if v.error]
        judged = {v.item_id: v.verdict for v in verdicts if v.verdict}
        report["preconditions"] = {
            "judge": judge.name,
            "hallucination_rate": bootstrap_mean_ci(
                [1 if v.verdict == "hallucinated" else 0 for v in verdicts if v.verdict]
            ).as_dict(),
            "hallucinated": [
                {"test_id": v.item_id, "confidence": v.confidence, "rationale": v.rationale}
                for v in hallucinated
            ],
            "errors": [{"test_id": v.item_id, "error": v.error} for v in errors],
        }
        if human_labels:
            report["preconditions"]["calibration"] = calibrate_judge(
                human_labels, judged
            ).as_dict()

    return report


def write_report(report: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text(markdown_summary(report), encoding="utf-8")
    return json_path


def markdown_summary(report: dict) -> str:
    meta = report["meta"]
    cov = report["coverage"]["rate"]
    lines = [
        "# testgen-evals report",
        "",
        f"{meta['n_requirements']} requirements / {meta['n_tests']} tests — "
        f"embeddings: `{meta['embedding_provider']}`",
        "",
        f"**Coverage:** {cov['point']:.1%} "
        f"(95% CI [{cov['ci'][0]:.1%}, {cov['ci'][1]:.1%}], n={cov['n']}) — "
        f"{len(report['coverage']['uncovered'])} uncovered requirement(s).",
        "",
        f"**Redundancy:** {report['redundancy']['rate']:.1%} of tests sit in "
        f"{len(report['redundancy']['groups'])} near-duplicate group(s).",
        "",
        f"**Traceability:** declared-link precision {report['traceability']['declared_precision']:.1%}; "
        f"{len(report['traceability']['suspect_links'])} suspect link(s), "
        f"{len(report['traceability']['missing_links'])} candidate missing link(s).",
    ]
    if "preconditions" in report:
        pre = report["preconditions"]
        hr = pre["hallucination_rate"]
        lines += [
            "",
            f"**Preconditions (judge: `{pre['judge']}`):** "
            f"{hr['point']:.1%} hallucination rate "
            f"(95% CI [{hr['ci'][0]:.1%}, {hr['ci'][1]:.1%}]).",
        ]
        if "calibration" in pre:
            cal = pre["calibration"]
            lines.append(
                f"Judge calibration vs {cal['n']} human labels: "
                f"accuracy {cal['accuracy']:.1%}, kappa {cal['kappa']:.2f}."
            )
    lines.append("")
    return "\n".join(lines)
