"""Retrieval metrics implemented directly (no evaluation libraries)."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def first_relevant_rank(ranked_ids: Sequence[str], relevant: Iterable[str], k: int | None = None) -> int | None:
    """1-based rank of the first relevant item within the top k (None if absent)."""
    rel = set(relevant)
    for i, cid in enumerate(ranked_ids[: k if k is not None else len(ranked_ids)], start=1):
        if cid in rel:
            return i
    return None


def hit_at_k(ranked_ids: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant item appears in the top k, else 0.0."""
    return 1.0 if first_relevant_rank(ranked_ids, relevant, k) is not None else 0.0


def reciprocal_rank(ranked_ids: Sequence[str], relevant: Iterable[str], k: int | None = None) -> float:
    """1/rank of the first relevant item within the top k (0.0 if none)."""
    r = first_relevant_rank(ranked_ids, relevant, k)
    return 0.0 if r is None else 1.0 / r


def hit_rate_at_k(runs: Sequence[Sequence[str]], relevants: Sequence[Iterable[str]], k: int) -> float:
    if len(runs) != len(relevants):
        raise ValueError("runs and relevants must have equal length")
    if not runs:
        return float("nan")
    return float(np.mean([hit_at_k(r, rel, k) for r, rel in zip(runs, relevants)]))


def mean_reciprocal_rank(runs: Sequence[Sequence[str]], relevants: Sequence[Iterable[str]], k: int | None = None) -> float:
    if len(runs) != len(relevants):
        raise ValueError("runs and relevants must have equal length")
    if not runs:
        return float("nan")
    return float(np.mean([reciprocal_rank(r, rel, k) for r, rel in zip(runs, relevants)]))


def group_coverage_at_k(ranked_docs: Sequence[str], groups: Sequence[set[str]], k: int) -> float:
    """Fraction of evidence groups (e.g. the documents a multi-document question needs) present in top k."""
    if not groups:
        return float("nan")
    top = set(ranked_docs[:k])
    return float(np.mean([1.0 if g & top else 0.0 for g in groups]))


def latency_summary(ms: Sequence[float]) -> dict:
    a = np.asarray(ms, dtype=float)
    if a.size == 0:
        return {"mean_ms": float("nan"), "p50_ms": float("nan"), "p95_ms": float("nan")}
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95))}
