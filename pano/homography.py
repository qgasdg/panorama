"""Homography estimation by the direct linear transform (DLT), and applying a homography.

A homography H (3x3, defined up to scale) maps a point (x, y) of one image to (x', y') of another:

    [x' w, y' w, w]^T = H [x, y, 1]^T,   then divide by w.

DLT (Lecture 7, p.41): every match (x, y) -> (x', y') gives two linear equations in the nine
entries h of H. Stacking n >= 4 matches gives A h = 0 with A of size 2n x 9, and h is the
eigenvector of A^T A with the smallest eigenvalue (equivalently, the last right singular vector
of A).

Coordinate normalization (Hartley 1997, "In defense of the eight-point algorithm"; not in the
lecture): pixel coordinates in the hundreds make the columns of A differ in scale by up to
~10^6 (x x' vs 1), so A^T A is badly conditioned. Each point set is shifted to zero mean and
scaled so the mean distance from the origin is sqrt(2); H is solved there and mapped back.
It is off by default, so the pipeline starts as in the lecture; experiment E3 turns it on
(normalize=True) and compares.
"""
import numpy as np


def to_homogeneous(xy):
    """(N, 2) points -> (N, 3) with a trailing 1."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.hstack([xy, np.ones((len(xy), 1))])


def apply_homography(H, xy):
    """Map (N, 2) points by H.

    Points on the line where w = 0 are sent to infinity and come back as inf (or nan when the
    numerator is also 0); check with np.isfinite. Points with w < 0 come back finite but lie
    behind the camera, on the wrong side of the image.
    """
    p = to_homogeneous(xy) @ np.asarray(H, dtype=np.float64).T
    w = p[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / w


def normalizing_transform(xy):
    """3x3 similarity T with T(xy) at zero mean and mean distance sqrt(2) from the origin."""
    xy = np.asarray(xy, dtype=np.float64)
    c = xy.mean(axis=0)
    d = np.sqrt(((xy - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1.0]])


def dlt_matrix(src, dst):
    """The 2n x 9 matrix A of A h = 0, with h = H row by row (h11 h12 h13 h21 ... h33).

    From x' = (h1 . p) / (h3 . p) and y' = (h2 . p) / (h3 . p), with p = (x, y, 1):
        [ p^T   0^T  -x' p^T ] h = 0
        [ 0^T   p^T  -y' p^T ] h = 0
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    p = to_homogeneous(src)
    zero = np.zeros((n, 3))
    rows_x = np.hstack([p, zero, -dst[:, :1] * p])
    rows_y = np.hstack([zero, p, -dst[:, 1:2] * p])
    A = np.empty((2 * n, 9))
    A[0::2], A[1::2] = rows_x, rows_y
    return A


def solve_nullspace(A, solver="eig"):
    """Unit vector h minimising |A h|.

    solver="eig": eigenvector of A^T A with the smallest eigenvalue, as in the lecture.
    solver="svd": last right singular vector of A. Same answer in exact arithmetic, but it works on
                  A directly instead of A^T A, whose condition number is the square of A's.
    """
    if solver == "eig":
        _, vecs = np.linalg.eigh(A.T @ A)   # eigenvalues in ascending order
        return vecs[:, 0]
    if solver == "svd":
        return np.linalg.svd(A)[2][-1]
    raise ValueError(f"unknown solver {solver!r}")


def dlt_homography(src, dst, normalize=False, solver="eig"):
    """H with dst ~ H src from n >= 4 matches, by DLT. Scaled so H[2, 2] = 1 when possible.

    src, dst: (n, 2) matching points (x, y). With n = 4 the fit is exact; with more it is the
    least-squares solution of the algebraic error |A h|, not of the pixel distance.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching point pairs")
    if normalize:
        Ts, Td = normalizing_transform(src), normalizing_transform(dst)
        src_n = apply_homography(Ts, src)
        dst_n = apply_homography(Td, dst)
    else:
        src_n, dst_n = src, dst
    H = solve_nullspace(dlt_matrix(src_n, dst_n), solver).reshape(3, 3)
    if normalize:
        H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)


def transfer_error(H, src, dst):
    """Per-match distance in pixels between H(src) and dst.

    The reprojection error of experiment E3 is the mean of this over the hand-marked check points.
    """
    return np.sqrt(((apply_homography(H, src) - np.asarray(dst, dtype=np.float64)) ** 2).sum(axis=1))
