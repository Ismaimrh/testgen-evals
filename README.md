# testgen-evals

**An evaluation harness for LLM-generated test cases.** Given requirements and the tests an LLM generated from them, it answers the four questions that decide whether generated tests are usable:

1. **Coverage** — which requirements have no test that plausibly verifies them?
2. **Redundancy** — which tests are near-duplicates of each other? (semantic dedup, grouped transitively)
3. **Traceability** — which *declared* requirement↔test links are semantically suspect, and which strong links were never declared?
4. **Hallucinated preconditions** — which tests smuggle in setup assumptions the requirement never stated? (LLM-as-judge, calibrated)

And it does it with the statistical rigor most eval scripts skip: **bootstrap confidence intervals** on every rate, **Cohen's kappa** for judge agreement, and **judge calibration against a human-labeled sample** before the judge's verdicts are trusted at scale.

```
$ testgen-evals run --requirements reqs.jsonl --tests generated.jsonl --judge anthropic -o out/

Coverage: 83.3% (95% CI [50.0%, 100.0%], n=6) — 1 uncovered requirement(s).
Redundancy: 25.0% of tests sit in 1 near-duplicate group(s).
Traceability: declared-link precision 87.5%; 1 suspect link(s), 3 candidate missing link(s).
Preconditions (judge: anthropic): 25.0% hallucination rate (95% CI [0.0%, 62.5%]).
Judge calibration vs 8 human labels: accuracy 100.0%, kappa 1.00.
```

Exit code is non-zero when anything needs human attention — drop it in CI.

## Why this exists

Generating test cases with LLMs is easy; knowing whether they're any good is not. Teams ship generated tests that look plausible, cover 60% of the spec, duplicate each other three ways, and quietly assume vehicle states no requirement ever mentioned. Catching that requires an eval harness, and eval harnesses without confidence intervals or judge calibration produce numbers nobody should act on.

## Install

```bash
pip install testgen-evals                      # core: hashing embeddings only
pip install "testgen-evals[local]"             # + sentence-transformers
pip install "testgen-evals[vertex]"            # + Vertex AI embeddings
```

## Embeddings: graceful degradation

Provider chain, first available wins (`--embeddings vertex,sentence-transformers,hashing`):

| Provider | Needs | Quality |
|---|---|---|
| `vertex` (`text-embedding-005`) | `[vertex]` extra + ADC credentials | best |
| `sentence-transformers` (`all-MiniLM-L6-v2`) | `[local]` extra | good, offline |
| `hashing` (char n-gram TF) | nothing | degraded — loudly logged, exists so the harness runs anywhere |

**Similarity thresholds do not transfer across providers.** Calibrate them per provider with `stats.calibrate_threshold` against a few labeled pairs instead of trusting the defaults.

## Judges

`--judge anthropic` (needs `ANTHROPIC_API_KEY`) or `--judge openai-compatible --judge-base-url ...` (any `/v1/chat/completions` endpoint: OpenAI, Mistral, vLLM, a corporate gateway). Adjudication is **async with bounded concurrency and retries** — a batch that takes 31 minutes sequentially takes about `31 / concurrency` minutes, and one failed item yields an error verdict instead of killing the run.

Before trusting a judge, calibrate it: pass `--human-labels labels.csv` (`test_id,label`) and read the accuracy/kappa in the report. A judge that can't beat a human sample doesn't get to grade thousands of tests.

## Input formats

`requirements.jsonl`: `{"id": "...", "text": "..."}` per line.
`tests.jsonl`: `{"id", "title", "steps": [...], "expected", "preconditions", "covers": ["REQ-..."]}` — unknown fields are preserved.

Requirements living in ReqIF/DOORS/Codebeamer? Extract them with [reqif-mcp](https://github.com/…/reqif-mcp), its sibling project.

## Outputs

`report.json` (full detail: every uncovered requirement, duplicate pair, suspect link, hallucination verdict with rationale) and `summary.md`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The test suite runs fully offline (hashing embeddings + mock judge) against a synthetic ADAS fixture with planted defects: one uncovered requirement, one near-duplicate pair, one mistraced test, two hallucinated preconditions. No proprietary data anywhere in this repo.

## Roadmap

- [ ] Judge ensembles + inter-judge kappa in the report
- [ ] Streamlit report UI
- [ ] Mutation-style requirement perturbations to test suite sensitivity
- [ ] reqif-mcp integration: pull requirements straight from a baseline

## License

MIT
