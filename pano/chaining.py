"""Chaining pairwise homographies so that every frame maps into one reference frame.

The lectures cover two images only (spec 2.2). Chaining extends that by matrix products: a
homography is a 3x3 matrix acting on homogeneous coordinates, so "map frame 2 to frame 1, then
frame 1 to frame 0" is the single matrix

    H_{0<-2} = H_{0<-1} @ H_{1<-2}        (the right factor acts first).

Convention: pair[i] = H_{i<-i+1} maps points of frame i+1 to frame i, i.e. it is
ransac_homography(points in frame i+1, matching points in frame i).H. Frames before the reference
are reached through the inverse, H_{i+1<-i} = inv(pair[i]).

Experiment E8 compares reference "first" and "middle" (`stretch` gives the area stretch of a frame);
experiment E7 looks at the error accumulated along the chain.
"""
import numpy as np

from .homography import apply_homography
from .matching import match_descriptors
from .ransac import ransac_homography
from .warping import image_corners


def reference_index(n_frames, reference="middle"):
    """Index of the reference frame: "first", "middle" (n // 2), or an int."""
    if reference == "first":
        return 0
    if reference == "middle":
        return n_frames // 2
    ref = int(reference)
    if not 0 <= ref < n_frames:
        raise ValueError(f"reference {ref} out of range for {n_frames} frames")
    return ref


def _scaled(H):
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def chain_to_reference(pair, reference="middle"):
    """Homographies H_{ref<-k} for every frame k from the n - 1 pairwise ones (see module docstring)."""
    n = len(pair) + 1
    ref = reference_index(n, reference)
    out = [None] * n
    out[ref] = np.eye(3)
    for k in range(ref + 1, n):                 # after the reference: H_{ref<-k} = H_{ref<-k-1} H_{k-1<-k}
        out[k] = _scaled(out[k - 1] @ pair[k - 1])
    for k in range(ref - 1, -1, -1):            # before it:          H_{ref<-k} = H_{ref<-k+1} H_{k+1<-k}
        out[k] = _scaled(out[k + 1] @ np.linalg.inv(pair[k]))
    return out


def pair_homographies(features, ratio=0.75, **ransac_kwargs):
    """pair[i] = H_{i<-i+1} for consecutive frames.

    features: list of (xy, desc) per frame, e.g. from sift_features. ransac_kwargs go to
    ransac_homography (n_iters, tau, refit, normalize, seed, ...). Returns (pair, results), where
    results[i] is the RansacResult of pair i (its .src, .dst are the matches it was fitted on).
    """
    pair, results = [], []
    for (xa, da), (xb, db) in zip(features[:-1], features[1:]):
        m, _ = match_descriptors(db, da, ratio)          # query frame i+1, find it in frame i
        src, dst = xb[m[:, 0]], xa[m[:, 1]]
        r = ransac_homography(src, dst, **ransac_kwargs)
        pair.append(r.H)
        results.append(r)
    return pair, results


def polygon_area(xy):
    """Area of a simple polygon given by its vertices in order (shoelace formula)."""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def stretch(H, shape):
    """Area of the frame after warping by H divided by its original area (E8)."""
    c = image_corners(shape)
    return polygon_area(apply_homography(H, c)) / polygon_area(c)
