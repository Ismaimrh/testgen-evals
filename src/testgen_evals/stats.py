"""Statistical rigor: the part most eval harnesses skip.

- Bootstrap confidence intervals for any rate computed over items — a
  coverage rate of 0.83 on 12 requirements means very little without its
  interval.
- Cohen's kappa for agreement (judge vs human labels, or judge vs judge) —
  raw accuracy flatters judges on imbalanced label sets.
- Judge calibration against a human-labeled sample: accuracy, kappa, and
  per-class confusion, the minimum bar before trusting a judge at scale.
- Threshold calibration for embedding similarity: pick the threshold that
  maximizes F1 against labeled positive/negative pairs, because thresholds
  do not transfer across embedding providers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(slots=True)
class BootstrapCI:
    point: float
    lower: float
    upper: float
    n: int
    n_resamples: int
    confidence: float

    def as_dict(self) -> dict:
        return {
            "point": round(self.point, 4),
            "ci": [round(self.lower, 4), round(self.upper, 4)],
            "n": self.n,
            "n_resamples": self.n_resamples,
            "confidence": self.confidence,
        }


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean of ``values``."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples, confidence)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    return BootstrapCI(
        point=float(arr.mean()),
        lower=float(np.quantile(means, alpha)),
        upper=float(np.quantile(means, 1 - alpha)),
        n=n,
        n_resamples=n_resamples,
        confidence=confidence,
    )


def cohens_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa between two label sequences of equal length."""
    if len(a) != len(b):
        raise ValueError("label sequences must have equal length")
    if not a:
        return 0.0
    labels = sorted(set(a) | set(b))
    index = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        cm[index[x], index[y]] += 1
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float((cm.sum(axis=1) @ cm.sum(axis=0)) / (n * n))
    if pe == 1.0:
        return 1.0
    return float((po - pe) / (1 - pe))


@dataclass(slots=True)
class CalibrationReport:
    n: int
    accuracy: float
    kappa: float
    confusion: dict[str, dict[str, int]]  # human label -> judge label -> count

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 4),
            "kappa": round(self.kappa, 4),
            "confusion": self.confusion,
        }


def calibrate_judge(
    human: dict[str, str], judged: dict[str, str]
) -> CalibrationReport:
    """Compare judge verdicts to human labels on the intersection of item ids."""
    ids = sorted(set(human) & set(judged))
    h = [human[i] for i in ids]
    j = [judged[i] for i in ids]
    confusion: dict[str, dict[str, int]] = {}
    correct = 0
    for hl, jl in zip(h, j):
        confusion.setdefault(hl, {}).setdefault(jl, 0)
        confusion[hl][jl] += 1
        correct += hl == jl
    return CalibrationReport(
        n=len(ids),
        accuracy=correct / len(ids) if ids else 0.0,
        kappa=cohens_kappa(h, j) if ids else 0.0,
        confusion=confusion,
    )


def calibrate_threshold(
    similarities: Sequence[float], labels: Sequence[int]
) -> dict:
    """Pick the similarity threshold maximizing F1 on labeled pairs.

    ``labels``: 1 = true match (e.g. test genuinely covers requirement),
    0 = non-match. Candidate thresholds are the observed similarity values.
    """
    sims = np.asarray(similarities, dtype=float)
    y = np.asarray(labels, dtype=int)
    if len(sims) == 0 or y.sum() == 0:
        return {"threshold": None, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    best = {"threshold": None, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for t in np.unique(sims):
        pred = sims >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best["f1"]:
            best = {
                "threshold": round(float(t), 4),
                "f1": round(f1, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
            }
    return best
