"""Minimal Okapi BM25 (lexical baseline) and Reciprocal Rank Fusion, implemented directly with NumPy.

Used as an additional experiment next to dense retrieval: financial questions often hinge on exact terms
("CASA ratio", "Schedule 3") that a 256/384-token sentence embedding may blur.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np

STOPWORDS = set("""a an and are as at be by for from has have how in is it its of on or that the this to was were what
which with did does do during than then there their per according its into been being over under""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    toks = []
    for t in TOKEN_RE.findall(text.lower()):
        t = t.replace(",", "")
        if t and t not in STOPWORDS:
            toks.append(t)
    return toks


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lens = np.zeros(self.n, dtype=np.float32)
        for i, t in enumerate(texts):
            c = Counter(tokenize(t))
            lens[i] = sum(c.values())
            for term, tf in c.items():
                postings[term].append((i, tf))
        self.doc_len = lens
        self.avgdl = float(lens.mean()) if self.n else 0.0
        self.postings = {t: (np.array([d for d, _ in p], dtype=np.int64), np.array([f for _, f in p], dtype=np.float32))
                         for t, p in postings.items()}
        self.idf = {t: math.log(1 + (self.n - len(p[0]) + 0.5) / (len(p[0]) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            s[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[ids])
        return s

    def top_k(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        s = self.scores(query)
        if allowed is not None:
            mask = np.full(self.n, -np.inf, dtype=np.float32)
            mask[allowed] = 0.0
            s = s + mask
        k = min(k, self.n if allowed is None else len(allowed))
        idx = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx if np.isfinite(s[i]) and s[i] > 0]  # 0 = no term matched


def rrf(rankings: Iterable[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    agg: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            agg[d] += 1.0 / (k + r)
    return sorted(agg.items(), key=lambda x: -x[1])
