"""Representation geometry: layer scores, steering directions, calibrated cosine scores.

Centering. Residual-stream activations share a large common component (and a few massive
dimensions), so the raw cosine between almost any two of them is high and differences between
labels are squeezed into a narrow band. By default every vector is centered on the *balanced*
mean -- the average of the per-label means, so frequent labels do not dominate -- before any
cosine is taken. ``center=False`` gives the raw version; both are reported.

Directions (SteeringSafety, App. A.1.1, one direction per label, label vs. the rest):
  DiffInMeans  d = mean(pos) - mean(neg), neg being the average of the other labels' means
  PCA          the first principal component of pos together with an equal-sized, label-
               balanced draw of neg, sign-flipped so that pos projects above neg
Both are normalised to unit length, as in the paper.

Calibration. Cosines with different directions are not on one scale: a label whose spans sit
far from the rest has a larger typical cosine than one in the middle. Each direction therefore
gets a threshold t (midpoint between the mean cosine of its own label and the balanced mean
cosine of the other labels) and a scale s (the std of its cosine over the fit sample), both
measured on the spans it was fit on. The calibrated score z = (cos - t) / s is > 0 on the
label's side of the boundary, and comparable across labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

METHODS = ("dim", "pca")


def _unit(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


def balanced_mean(X: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    return np.stack([X[y == c].mean(0) for c in range(K) if (y == c).any()]).mean(0)


def class_cos_matrix(X: np.ndarray, y: np.ndarray, K: int, center: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mean pairwise cosine between and within labels, without the n x n matrix.

    With unit vectors u_i and per-label sums S_c = sum_{i in c} u_i:
      mean cos within c   = (|S_c|^2 - n_c) / (n_c (n_c - 1))     (self-pairs excluded)
      mean cos c vs c'    = S_c . S_c' / (n_c n_c')
    which is exactly the block average of the full similarity matrix.
    Returns (M [K, K], n [K]).
    """
    X = X.astype(np.float32, copy=False)
    if center:
        X = X - balanced_mean(X, y, K)
    U = _unit(X)
    n = np.array([(y == c).sum() for c in range(K)], dtype=np.float64)
    S = np.stack([U[y == c].sum(0) for c in range(K)]).astype(np.float64)
    G = S @ S.T
    with np.errstate(invalid="ignore", divide="ignore"):
        M = G / np.outer(n, n)
        M[np.diag_indices(K)] = (np.diag(G) - n) / (n * (n - 1))
    return M, n


def separation_scores(M: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per label: intra = M[c, c]; inter = mean cosine over all pairs (i in c, j not in c);
    score = intra - inter. Returns (intra, inter, score)."""
    K = len(n)
    intra = np.diag(M).copy()
    inter = np.empty(K)
    for c in range(K):
        others = [o for o in range(K) if o != c]
        inter[c] = (M[c, others] * n[others]).sum() / n[others].sum()
    return intra, inter, intra - inter


@dataclass
class Directions:
    layer: int
    mu: np.ndarray                              # [d] centering vector
    vec: dict[str, np.ndarray]                  # method -> [K, d] unit directions
    t: dict[str, np.ndarray] = field(default_factory=dict)   # method -> [K] thresholds
    s: dict[str, np.ndarray] = field(default_factory=dict)   # method -> [K] scales
    pc1_evr: np.ndarray | None = None           # [K] variance share of the PCA direction
    n_fit: np.ndarray | None = None             # [K] spans per label used for fitting

    def cos(self, X: np.ndarray, method: str) -> np.ndarray:
        U = _unit(X.astype(np.float32, copy=False) - self.mu)
        return U @ self.vec[method].T

    def z(self, X: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
        c = self.cos(X, method)
        return (c - self.t[method]) / self.s[method], c


def _pc1(Z: np.ndarray) -> tuple[np.ndarray, float]:
    Zt = torch.from_numpy(Z - Z.mean(0))
    _, S, Vh = torch.linalg.svd(Zt, full_matrices=False)
    evr = float(S[0] ** 2 / (S ** 2).sum())
    return Vh[0].numpy(), evr


def fit_directions(X: np.ndarray, y: np.ndarray, K: int, layer: int, seed: int = 0) -> Directions:
    X = X.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed + layer)
    means = np.stack([X[y == c].mean(0) for c in range(K)])
    mu = means.mean(0)
    dim = np.empty((K, X.shape[1]), dtype=np.float32)
    pca = np.empty_like(dim)
    evr = np.empty(K)
    for c in range(K):
        others = [o for o in range(K) if o != c]
        dim[c] = means[c] - means[others].mean(0)
        pos = X[y == c]
        per = int(np.ceil(len(pos) / len(others)))
        neg = np.concatenate([
            X[y == o][rng.choice((y == o).sum(), size=min(per, (y == o).sum()), replace=False)]
            for o in others])
        pc, evr[c] = _pc1(np.concatenate([pos, neg]))
        if (pos.mean(0) - neg.mean(0)) @ pc < 0:
            pc = -pc
        pca[c] = pc
    D = Directions(layer=layer, mu=mu, vec={"dim": _unit(dim), "pca": _unit(pca)}, pc1_evr=evr,
                   n_fit=np.array([(y == c).sum() for c in range(K)]))
    for m in METHODS:
        C = D.cos(X, m)                                            # [n, K]
        cls = np.stack([C[y == c].mean(0) for c in range(K)])      # [K(label), K(direction)]
        pos_mean = np.diag(cls)
        neg_mean = np.array([np.delete(cls[:, c], c).mean() for c in range(K)])
        D.t[m] = (pos_mean + neg_mean) / 2
        D.s[m] = C.std(0)
    return D


def direction_cos(D: Directions) -> dict[str, np.ndarray]:
    """Cosine between the directions of every label pair, per method, and DIM vs PCA."""
    out = {m: D.vec[m] @ D.vec[m].T for m in METHODS}
    out["dim_vs_pca"] = np.sum(D.vec["dim"] * D.vec["pca"], axis=1)
    return out
