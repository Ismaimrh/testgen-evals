"""CLI: testgen-evals run --requirements reqs.jsonl --tests tests.jsonl -o out/"""

from __future__ import annotations

import csv
import logging
import sys

import click

from .embeddings import auto_provider
from .models import load_requirements, load_tests
from .runner import RunConfig, markdown_summary, run_eval, write_report


@click.group()
def cli() -> None:
    """Evaluation harness for LLM-generated test cases."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


@cli.command()
@click.option("--requirements", "req_path", required=True, type=click.Path(exists=True))
@click.option("--tests", "tests_path", required=True, type=click.Path(exists=True))
@click.option("-o", "--out", "out_dir", default="eval_out", show_default=True)
@click.option(
    "--embeddings",
    default="vertex,sentence-transformers,hashing",
    show_default=True,
    help="Provider preference chain, comma-separated.",
)
@click.option("--coverage-threshold", default=0.55, show_default=True)
@click.option("--redundancy-threshold", default=0.85, show_default=True)
@click.option("--trace-threshold", default=0.55, show_default=True)
@click.option(
    "--judge",
    type=click.Choice(["none", "anthropic", "openai-compatible"]),
    default="none",
    show_default=True,
)
@click.option("--judge-model", default="claude-sonnet-4-6", show_default=True)
@click.option("--judge-base-url", default=None, help="Base URL for openai-compatible judges.")
@click.option("--judge-concurrency", default=8, show_default=True)
@click.option(
    "--human-labels",
    type=click.Path(exists=True),
    default=None,
    help="CSV with columns: test_id,label — enables judge calibration.",
)
def run(
    req_path: str,
    tests_path: str,
    out_dir: str,
    embeddings: str,
    coverage_threshold: float,
    redundancy_threshold: float,
    trace_threshold: float,
    judge: str,
    judge_model: str,
    judge_base_url: str | None,
    judge_concurrency: int,
    human_labels: str | None,
) -> None:
    """Run the full evaluation and write report.json + summary.md."""
    requirements = load_requirements(req_path)
    tests = load_tests(tests_path)
    provider = auto_provider([p.strip() for p in embeddings.split(",") if p.strip()])

    judge_impl = None
    if judge == "anthropic":
        from .judge import AnthropicJudge

        judge_impl = AnthropicJudge(model=judge_model)
    elif judge == "openai-compatible":
        from .judge import OpenAICompatibleJudge

        if not judge_base_url:
            raise click.UsageError("--judge-base-url is required for openai-compatible")
        judge_impl = OpenAICompatibleJudge(base_url=judge_base_url, model=judge_model)

    labels = None
    if human_labels:
        with open(human_labels, encoding="utf-8") as f:
            labels = {row["test_id"]: row["label"].strip().lower() for row in csv.DictReader(f)}

    config = RunConfig(
        coverage_threshold=coverage_threshold,
        redundancy_threshold=redundancy_threshold,
        trace_threshold=trace_threshold,
        judge_concurrency=judge_concurrency,
    )
    report = run_eval(requirements, tests, provider, config, judge_impl, labels)
    path = write_report(report, out_dir)
    click.echo(markdown_summary(report))
    click.echo(f"Full report: {path}")
    # Non-zero exit if anything needs human attention: CI-friendly.
    needs_attention = (
        report["coverage"]["uncovered"]
        or report["redundancy"]["groups"]
        or report["traceability"]["suspect_links"]
        or report.get("preconditions", {}).get("hallucinated")
    )
    sys.exit(1 if needs_attention else 0)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
