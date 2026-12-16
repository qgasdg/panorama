"""Robust homography estimation by RANSAC (Lecture 7, pp.42-64).

As in the lecture, each iteration
  1. picks 4 random matches,
  2. computes H from them by DLT,
  3. counts the inliers: matches whose transfer error |H(p) - p'| is below tau pixels (p.57).
After a fixed number of iterations the H with the most inliers wins.

Two steps beyond the lecture are behind flags and off by default, so the pipeline starts as in the
lecture and experiments turn them on:
  refit=True     re-solve DLT on all inliers of the best sample (spec 2.2 hint: the 4 matches are
                 "the best sample, not the best homography"; Hartley & Zisserman, Alg. 4.4). E3.
  adaptive=True  stop once N = log(1 - p) / log(1 - w^4) iterations have been run, with w the best
                 inlier ratio so far (Fischler & Bolles 1981; Hartley & Zisserman, Sec. 4.7.1).
`iterations_needed` gives that N on its own, for experiment E2.
"""
from dataclasses import dataclass

import numpy as np

from .homography import dlt_homography, transfer_error

SAMPLE_SIZE = 4


@dataclass
class RansacResult:
    H: np.ndarray          # 3x3, H[2, 2] = 1 when possible
    inliers: np.ndarray    # (n,) bool, inliers of the returned H
    sample: np.ndarray     # (4,) indices of the best sample
    n_iters: int           # iterations actually run
    src: np.ndarray = None # (n, 2) the matches it was fitted on, kept for the experiments
    dst: np.ndarray = None

    @property
    def n_inliers(self):
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self):
        return self.n_inliers / len(self.inliers)


def iterations_needed(inlier_ratio, confidence=0.99, sample_size=SAMPLE_SIZE):
    """Iterations N so that, with probability `confidence`, at least one sample is all inliers:
    1 - (1 - w^s)^N >= p  =>  N = log(1 - p) / log(1 - w^s)."""
    w_s = inlier_ratio ** sample_size
    if w_s >= 1:
        return 1
    if w_s <= 0:
        return np.inf
    return int(np.ceil(np.log(1 - confidence) / np.log(1 - w_s)))


def ransac_homography(src, dst, n_iters=500, tau=3.0, refit=False, adaptive=False,
                      confidence=0.99, normalize=False, solver="eig", seed=None):
    """H with dst ~ H src from matches containing outliers.

    src, dst: (n, 2) matched points, n >= 4. tau: inlier threshold in pixels.
    n_iters: number of iterations (an upper bound when adaptive=True).
    normalize, solver: passed to dlt_homography for every fit.
    seed: for the random samples; experiment E4 repeats runs with different seeds.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < SAMPLE_SIZE or n != len(dst):
        raise ValueError("need at least 4 matching point pairs")
    rng = np.random.default_rng(seed)

    best_count, best_H, best_inl, best_sample = -1, None, None, None
    limit = n_iters
    it = 0
    while it < limit:
        it += 1
        sample = rng.choice(n, SAMPLE_SIZE, replace=False)
        H = dlt_homography(src[sample], dst[sample], normalize=normalize, solver=solver)
        inl = transfer_error(H, src, dst) < tau        # nan / inf (degenerate H) count as outliers
        count = int(inl.sum())
        if count > best_count:
            best_count, best_H, best_inl, best_sample = count, H, inl, sample
            if adaptive:
                limit = min(n_iters, max(it, iterations_needed(count / n, confidence)))

    if refit and best_count >= SAMPLE_SIZE:
        H = dlt_homography(src[best_inl], dst[best_inl], normalize=normalize, solver=solver)
        return RansacResult(H, transfer_error(H, src, dst) < tau, best_sample, it, src, dst)
    return RansacResult(best_H, best_inl, best_sample, it, src, dst)
