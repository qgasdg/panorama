"""Descriptor matching: nearest neighbour with the ratio test.

    1. Euclidean distance between every pair of descriptors      -> pairwise_distances
    2. nearest and second-nearest neighbour in the other set     -> two_nearest
    3. keep a match when d1 < ratio * d2 (ratio=None: keep all)  -> match_descriptors

The ratio test asks whether the best candidate is clearly better than the runner-up. A feature on
a repeated pattern has several near-equal candidates, so d1 / d2 is close to 1 and it is dropped
even when d1 itself is small.
"""
import numpy as np


def pairwise_distances(da, db):
    """Step 1. (N, M) Euclidean distances, using |a - b|^2 = |a|^2 + |b|^2 - 2 a.b.

    Rounding can make the expansion slightly negative for identical vectors, so it is clipped at 0.
    """
    da = np.asarray(da, dtype=np.float64)
    db = np.asarray(db, dtype=np.float64)
    sq = (da * da).sum(1)[:, None] + (db * db).sum(1)[None, :] - 2.0 * da @ db.T
    return np.sqrt(np.maximum(sq, 0.0))


def two_nearest(da, db, chunk=2048):
    """Step 2. For each row of `da`: index of its nearest row in `db`, and the distances to the
    nearest and second-nearest rows. Rows of `da` are processed in chunks so the distance matrix
    never holds more than chunk x M entries. d2 is inf when `db` has a single row.
    Returns (idx (N,), d1 (N,), d2 (N,)).
    """
    n, m = len(da), len(db)
    idx = np.zeros(n, dtype=int)
    d1 = np.full(n, np.inf)
    d2 = np.full(n, np.inf)
    if n == 0 or m == 0:
        return idx, d1, d2
    for s in range(0, n, chunk):
        d = pairwise_distances(da[s:s + chunk], db)
        rows = np.arange(len(d))
        if m == 1:
            idx[s:s + chunk], d1[s:s + chunk] = 0, d[:, 0]
            continue
        two = np.argpartition(d, 1, axis=1)[:, :2]        # the two smallest, in any order
        a, b = d[rows, two[:, 0]], d[rows, two[:, 1]]
        first = np.where(a <= b, two[:, 0], two[:, 1])
        idx[s:s + chunk] = first
        d1[s:s + chunk] = np.minimum(a, b)
        d2[s:s + chunk] = np.maximum(a, b)
    return idx, d1, d2


def match_descriptors(da, db, ratio=0.75):
    """Step 3. Matches from `da` to `db` as (K, 2) index pairs (i into da, j into db), and the
    distance of each match (K,).

    ratio=None turns the ratio test off: every row of `da` is matched to its nearest neighbour.
    Several rows of `da` may match the same row of `db`; this baseline does not forbid it.
    """
    idx, d1, d2 = two_nearest(da, db)
    i = np.arange(len(idx))
    if len(db) == 0:
        keep = np.zeros(len(idx), bool)
    elif ratio is None:
        keep = np.ones(len(idx), bool)
    else:
        keep = d1 < ratio * d2
    return np.stack([i[keep], idx[keep]], axis=1), d1[keep]
