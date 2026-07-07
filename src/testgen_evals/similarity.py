"""Similarity-based metrics: coverage, redundancy, traceability.

All functions take pre-computed L2-normalized embedding matrices, so cosine
similarity is a single vectorized matmul — no Python-level pair loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Requirement, TestCase


def similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between two sets of normalized embeddings."""
    return a @ b.T


# ---------------------------------------------------------------- coverage


@dataclass(slots=True)
class CoverageResult:
    covered: list[dict]  # {req_id, best_test_id, similarity}
    uncovered: list[dict]  # {req_id, best_test_id, similarity}
    threshold: float

    @property
    def coverage_rate(self) -> float:
        total = len(self.covered) + len(self.uncovered)
        return len(self.covered) / total if total else 0.0

    @property
    def per_requirement_hits(self) -> list[int]:
        """1/0 per requirement — the resample unit for bootstrap CIs."""
        return [1] * len(self.covered) + [0] * len(self.uncovered)


def coverage(
    requirements: list[Requirement],
    tests: list[TestCase],
    req_emb: np.ndarray,
    test_emb: np.ndarray,
    threshold: float,
) -> CoverageResult:
    """A requirement is covered if its best-matching test clears ``threshold``."""
    result = CoverageResult(covered=[], uncovered=[], threshold=threshold)
    if not tests:
        result.uncovered = [
            {"req_id": r.id, "best_test_id": None, "similarity": 0.0} for r in requirements
        ]
        return result
    sims = similarity_matrix(req_emb, test_emb)
    best_idx = sims.argmax(axis=1)
    best_sim = sims[np.arange(len(requirements)), best_idx]
    for i, req in enumerate(requirements):
        entry = {
            "req_id": req.id,
            "best_test_id": tests[int(best_idx[i])].id,
            "similarity": round(float(best_sim[i]), 4),
        }
        (result.covered if best_sim[i] >= threshold else result.uncovered).append(entry)
    return result


# -------------------------------------------------------------- redundancy


@dataclass(slots=True)
class RedundancyResult:
    pairs: list[dict]  # {test_a, test_b, similarity}
    groups: list[list[str]]  # connected components of size >= 2
    threshold: float
    n_tests: int = 0

    @property
    def redundancy_rate(self) -> float:
        """Share of tests that belong to some near-duplicate group."""
        in_groups = sum(len(g) for g in self.groups)
        return in_groups / self.n_tests if self.n_tests else 0.0


def redundancy(
    tests: list[TestCase], test_emb: np.ndarray, threshold: float
) -> RedundancyResult:
    """Near-duplicate detection: pairs above threshold, grouped transitively.

    Vectorized pair extraction (upper triangle of the similarity matrix) and
    union-find grouping — the generalized form of a semantic dedup engine.
    """
    n = len(tests)
    result = RedundancyResult(pairs=[], groups=[], threshold=threshold, n_tests=n)
    if n < 2:
        return result
    sims = similarity_matrix(test_emb, test_emb)
    iu = np.triu_indices(n, k=1)
    mask = sims[iu] >= threshold
    rows, cols = iu[0][mask], iu[1][mask]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    order = np.argsort(-sims[rows, cols])
    for k in order:
        a, b = int(rows[k]), int(cols[k])
        result.pairs.append(
            {"test_a": tests[a].id, "test_b": tests[b].id, "similarity": round(float(sims[a, b]), 4)}
        )
        parent[find(a)] = find(b)

    components: dict[int, list[str]] = {}
    for i in range(n):
        components.setdefault(find(i), []).append(tests[i].id)
    result.groups = sorted(
        (sorted(g) for g in components.values() if len(g) >= 2), key=len, reverse=True
    )
    return result


# ------------------------------------------------------------ traceability


@dataclass(slots=True)
class TraceabilityResult:
    """Audit of *declared* trace links against semantic evidence.

    - supported: declared link where similarity >= threshold
    - suspect:   declared link with weak semantic evidence (possible mistrace)
    - missing:   strong semantic match with no declared link (candidate link)
    - unknown_refs: declared links pointing at nonexistent requirement ids
    """

    supported: list[dict] = field(default_factory=list)
    suspect: list[dict] = field(default_factory=list)
    missing: list[dict] = field(default_factory=list)
    unknown_refs: list[dict] = field(default_factory=list)

    @property
    def declared_precision(self) -> float:
        declared = len(self.supported) + len(self.suspect)
        return len(self.supported) / declared if declared else 0.0


def traceability(
    requirements: list[Requirement],
    tests: list[TestCase],
    req_emb: np.ndarray,
    test_emb: np.ndarray,
    threshold: float,
) -> TraceabilityResult:
    result = TraceabilityResult()
    req_index = {r.id: i for i, r in enumerate(requirements)}
    sims = similarity_matrix(test_emb, req_emb)  # tests x reqs

    declared: set[tuple[int, int]] = set()
    for t_i, tc in enumerate(tests):
        for ref in tc.covers:
            r_i = req_index.get(ref)
            if r_i is None:
                result.unknown_refs.append({"test_id": tc.id, "req_id": ref})
                continue
            declared.add((t_i, r_i))
            entry = {
                "test_id": tc.id,
                "req_id": ref,
                "similarity": round(float(sims[t_i, r_i]), 4),
            }
            (result.supported if sims[t_i, r_i] >= threshold else result.suspect).append(entry)

    strong = np.argwhere(sims >= threshold)
    for t_i, r_i in strong:
        if (int(t_i), int(r_i)) not in declared:
            result.missing.append(
                {
                    "test_id": tests[int(t_i)].id,
                    "req_id": requirements[int(r_i)].id,
                    "similarity": round(float(sims[t_i, r_i]), 4),
                }
            )
    result.missing.sort(key=lambda e: -e["similarity"])
    return result
