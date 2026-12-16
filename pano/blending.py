"""Blending warped frames with an alpha map (Lecture 7, p.36): out = a I1 + (1 - a) I2.

Outside the overlap a is 1 where only I1 is present and 0 where only I2 is. Inside the overlap:

  band="lecture"  a = 0.5 everywhere, a plain average. This is the alpha map drawn on p.36 (its
                  overlap pixels are all 128 out of 255).
  band=w (pixels) a falls linearly from 1 to 0 across a band of width w centred at the middle of
                  the overlap (experiment E6); w = 0 is a hard seam, each pixel from one frame.
  band="overlap"  the band is the whole overlap: a falls from 1 at the I1-only side to 0 at the
                  I2-only side.

The middle of the overlap is found line by line across the direction in which the frames are laid
out (rows for a horizontal pan, columns for a vertical one): on each line the overlap runs from a
to b, its middle is (a + b) / 2 and the whole-overlap band has width b - a. This assumes the pan is
mainly in one direction, which holds for both data sets.
"""
import numpy as np

from .warping import canvas_for, inverse_warp


def _overlap_lines(overlap):
    """First and last index of the overlap on each row (-1 where a row has none)."""
    has = overlap.any(axis=1)
    w = overlap.shape[1]
    a = np.where(has, overlap.argmax(axis=1), -1)
    b = np.where(has, w - 1 - overlap[:, ::-1].argmax(axis=1), -1)
    return a, b


def alpha_map(mask1, mask2, band="lecture"):
    """Weight of I1 at every canvas pixel (0 outside both images). See the module docstring."""
    mask1, mask2 = np.asarray(mask1, bool), np.asarray(mask2, bool)
    alpha = (mask1 & ~mask2).astype(np.float64)
    overlap = mask1 & mask2
    if not overlap.any():
        return alpha
    if band == "lecture":
        alpha[overlap] = 0.5
        return alpha

    # Lay the frames out left (I1 side) to right along the main direction of the pan.
    c1 = np.argwhere(mask1 & ~mask2).mean(axis=0) if (mask1 & ~mask2).any() else np.argwhere(mask1).mean(axis=0)
    c2 = np.argwhere(mask2 & ~mask1).mean(axis=0) if (mask2 & ~mask1).any() else np.argwhere(mask2).mean(axis=0)
    dy, dx = c2 - c1
    vertical = abs(dy) > abs(dx)
    flip = (dy if vertical else dx) < 0
    ov = overlap.T if vertical else overlap
    if flip:
        ov = ov[:, ::-1]

    a, b = _overlap_lines(ov)
    mid = (a + b) / 2.0
    width = (b - a).astype(np.float64) if band == "overlap" else np.full(len(a), float(band))
    x = np.arange(ov.shape[1], dtype=np.float64)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = np.where(width[:, None] > 0,
                        np.clip(0.5 - (x - mid[:, None]) / width[:, None], 0.0, 1.0),
                        (x <= mid[:, None]).astype(np.float64))      # width 0: hard seam
    if flip:
        ramp = ramp[:, ::-1]
    if vertical:
        ramp = ramp.T
    alpha[overlap] = ramp[overlap]
    return alpha


def blend(img1, mask1, img2, mask2, band="lecture"):
    """a I1 + (1 - a) I2 on a common canvas. Returns (blended, union mask)."""
    alpha = alpha_map(mask1, mask2, band)
    a = alpha[..., None] if np.ndim(img1) == 3 else alpha
    return a * img1 + (1 - a) * img2, mask1 | mask2


def composite(images, homographies, band="lecture", interp="bilinear"):
    """Warp every frame onto one canvas by its homography (to the reference frame) and blend them
    in order: frame 0 and 1 first, then the result with frame 2, and so on.
    Returns (panorama as float, mask of covered pixels, offset translation of the canvas)."""
    offset, shape = canvas_for(homographies, [im.shape for im in images])
    pano, mask = None, None
    for img, H in zip(images, homographies):
        warped, m = inverse_warp(img, offset @ H, shape, interp=interp)
        if pano is None:
            pano, mask = warped, m
        else:
            pano, mask = blend(pano, mask, warped, m, band)
    return pano, mask, offset
