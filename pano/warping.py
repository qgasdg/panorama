"""Warping an image by a homography onto a canvas (Lecture 7, pp.30-35).

Convention: H maps source pixel coordinates (x, y) to canvas coordinates (u, v). Pixel centres
are at integer coordinates, so a w x h image covers x in [0, w - 1] and y in [0, h - 1].

  inverse warping: for every canvas pixel, look up H^-1 (u, v) in the source and interpolate
                   (nearest or bilinear). No holes by construction.
  forward warping: send every source pixel to H (x, y) and give its value to the canvas pixel(s)
                   there: the nearest one, or the four around it with bilinear weights (splatting,
                   p.31). Overlapping contributions are averaged by weight. Canvas pixels that
                   receive nothing although they lie inside the warped image are holes.

Experiment E5 counts holes: `holes(forward_mask, footprint)`.
"""
import numpy as np

from .homography import apply_homography


def image_corners(shape):
    """The four corner pixel centres of an image of shape (h, w[, c]), clockwise from top-left."""
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)


def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


def canvas_for(homographies, shapes):
    """Smallest canvas holding every image warped by its homography.

    Returns (offset, (H, W)): `offset` is the translation to put in front of each homography
    (offset @ H) so that the canvas starts at (0, 0).
    """
    corners = np.vstack([apply_homography(H, image_corners(s)) for H, s in zip(homographies, shapes)])
    if not np.all(np.isfinite(corners)):
        raise ValueError("a corner maps to infinity; the homography is degenerate for this image")
    lo = np.floor(corners.min(axis=0))
    hi = np.ceil(corners.max(axis=0))
    w, h = (hi - lo).astype(int) + 1
    return translation(-lo[0], -lo[1]), (int(h), int(w))


def _as_channels(img):
    img = np.asarray(img, dtype=np.float64)
    return (img[..., None], True) if img.ndim == 2 else (img, False)


def _bbox_on_canvas(H, src_shape, out_shape):
    """Integer canvas box [u0, u1) x [v0, v1) that can be covered by the warped image."""
    c = apply_homography(H, image_corners(src_shape))
    oh, ow = out_shape
    u0, v0 = np.clip(np.floor(c.min(axis=0)).astype(int), 0, [ow, oh])
    u1, v1 = np.clip(np.ceil(c.max(axis=0)).astype(int) + 1, 0, [ow, oh])
    return u0, u1, v0, v1


def inverse_warp(img, H, out_shape, interp="bilinear", rows_per_chunk=256):
    """Warp `img` onto a canvas of `out_shape` = (H, W) by inverse mapping.

    interp: "bilinear" or "nearest". Returns (warped, mask): warped has the canvas shape (and the
    image's channels), zero outside the image; mask is True where the canvas pixel's preimage lies
    inside the source image. The mask is the footprint of the warped image.
    """
    src, squeeze = _as_channels(img)
    sh, sw, nc = src.shape
    oh, ow = out_shape
    out = np.zeros((oh, ow, nc))
    mask = np.zeros((oh, ow), bool)
    Hinv = np.linalg.inv(H)
    u0, u1, v0, v1 = _bbox_on_canvas(H, src.shape, out_shape)
    us = np.arange(u0, u1, dtype=np.float64)

    for va in range(v0, v1, rows_per_chunk):          # in strips, to bound memory on big canvases
        vb = min(va + rows_per_chunk, v1)
        uu, vv = np.meshgrid(us, np.arange(va, vb, dtype=np.float64))
        xy = apply_homography(Hinv, np.stack([uu.ravel(), vv.ravel()], axis=1))
        x, y = xy[:, 0], xy[:, 1]
        ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= sw - 1) & (y >= 0) & (y <= sh - 1)
        x, y = x[ok], y[ok]
        if interp == "nearest":
            vals = src[np.rint(y).astype(int), np.rint(x).astype(int)]
        elif interp == "bilinear":
            x0 = np.minimum(np.floor(x).astype(int), sw - 2)
            y0 = np.minimum(np.floor(y).astype(int), sh - 2)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            vals = (src[y0, x0] * (1 - fx) * (1 - fy) + src[y0, x0 + 1] * fx * (1 - fy)
                    + src[y0 + 1, x0] * (1 - fx) * fy + src[y0 + 1, x0 + 1] * fx * fy)
        else:
            raise ValueError(f"unknown interp {interp!r}")
        strip = np.zeros(((vb - va) * (u1 - u0), nc))
        strip[ok] = vals
        out[va:vb, u0:u1] = strip.reshape(vb - va, u1 - u0, nc)
        mask[va:vb, u0:u1] = ok.reshape(vb - va, u1 - u0)

    return (out[..., 0] if squeeze else out), mask


def forward_warp(img, H, out_shape, interp="nearest"):
    """Warp `img` onto a canvas of `out_shape` = (H, W) by forward mapping (splatting).

    interp: "nearest" gives each source pixel to the canvas pixel nearest to H (x, y);
            "bilinear" spreads it over the four canvas pixels around H (x, y) with bilinear weights.
    Where several source pixels land on one canvas pixel, their values are averaged by weight.
    Returns (warped, mask): mask is True where the canvas pixel received any weight.
    """
    src, squeeze = _as_channels(img)
    sh, sw, nc = src.shape
    oh, ow = out_shape
    xx, yy = np.meshgrid(np.arange(sw, dtype=np.float64), np.arange(sh, dtype=np.float64))
    uv = apply_homography(H, np.stack([xx.ravel(), yy.ravel()], axis=1))
    vals = src.reshape(-1, nc)
    keep = np.all(np.isfinite(uv), axis=1)
    uv, vals = uv[keep], vals[keep]

    if interp == "nearest":
        targets = [(np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int), np.ones(len(uv)))]
    elif interp == "bilinear":
        u0, v0 = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        fu, fv = uv[:, 0] - u0, uv[:, 1] - v0
        targets = [(u0, v0, (1 - fu) * (1 - fv)), (u0 + 1, v0, fu * (1 - fv)),
                   (u0, v0 + 1, (1 - fu) * fv), (u0 + 1, v0 + 1, fu * fv)]
    else:
        raise ValueError(f"unknown interp {interp!r}")

    acc = np.zeros((oh * ow, nc))
    wsum = np.zeros(oh * ow)
    for u, v, wt in targets:
        ok = (u >= 0) & (u < ow) & (v >= 0) & (v < oh) & (wt > 0)
        idx = v[ok] * ow + u[ok]
        wsum += np.bincount(idx, wt[ok], minlength=oh * ow)
        for ch in range(nc):
            acc[:, ch] += np.bincount(idx, wt[ok] * vals[ok, ch], minlength=oh * ow)

    mask = wsum > 0
    acc[mask] /= wsum[mask, None]
    out = acc.reshape(oh, ow, nc)
    return (out[..., 0] if squeeze else out), mask.reshape(oh, ow)


def holes(forward_mask, footprint):
    """Canvas pixels inside the warped image (footprint from inverse_warp) that forward warping missed."""
    return footprint & ~forward_mask
