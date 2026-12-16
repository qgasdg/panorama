"""Harris corner detector at a fixed scale, following the five steps of the lecture.

    1. partial derivatives Ix, Iy per pixel            -> sobel_gradients (+ optional pre-blur)
    2. M at each pixel, using the weights w             -> structure_tensor
    3. response R = det M - k (trace M)^2               -> harris_response
    4. thresholding R                                   -> harris_corners
    5. non-maximum suppression (only local maxima)      -> harris_corners
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .filters import gaussian_blur, box_sum, sobel_gradients


def to_gray_float(img):
    """Gray or BGR image -> float64 gray. uint8 input is scaled to [0, 1]; float input is kept
    as it is (assumed already in [0, 1])."""
    img = np.asarray(img)
    is_uint8 = img.dtype == np.uint8
    if img.ndim == 3:
        # BGR order (as read by cv2.imread), ITU-R BT.601 weights
        img = img[..., 2] * 0.299 + img[..., 1] * 0.587 + img[..., 0] * 0.114
    img = img.astype(np.float64)
    return img / 255.0 if is_uint8 else img


def image_gradients(gray, sigma_d=1.0):
    """Step 1. Ix, Iy after a Gaussian pre-blur of scale `sigma_d` (differentiation scale).

    sigma_d = 0 skips the pre-blur and uses the Sobel filter alone.
    """
    if sigma_d > 0:
        gray = gaussian_blur(gray, sigma_d)
    return sobel_gradients(gray)


def structure_tensor(ix, iy, sigma_i=2.0, window="gaussian", box_size=3):
    """Step 2. The three distinct entries of M = sum_W w(x, y) [[Ix^2, IxIy], [IxIy, Iy^2]].

    Summing the products over a window around every pixel is a correlation of each product
    image with w, so M for all pixels comes from three blurs.
      window="gaussian": w = g(sigma_i) (integration scale; the "fixed scale" of this detector)
      window="box":      w = 1 inside a box_size x box_size square, 0 outside (not rotation invariant)
    Returns (Sxx, Syy, Sxy).
    """
    ixx, iyy, ixy = ix * ix, iy * iy, ix * iy
    if window == "gaussian":
        return gaussian_blur(ixx, sigma_i), gaussian_blur(iyy, sigma_i), gaussian_blur(ixy, sigma_i)
    if window == "box":
        return box_sum(ixx, box_size), box_sum(iyy, box_size), box_sum(ixy, box_size)
    raise ValueError(f"unknown window: {window}")


def harris_response(sxx, syy, sxy, k=0.04):
    """Step 3. R = det M - k (trace M)^2 = l1 l2 - k (l1 + l2)^2, without computing eigenvalues."""
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    return det - k * trace * trace


def nonmax_suppression(R, radius=1):
    """Step 5. True where R is the maximum of its (2 radius + 1)^2 neighbourhood."""
    padded = np.pad(R, radius, mode="constant", constant_values=-np.inf)
    win = sliding_window_view(padded, (2 * radius + 1, 2 * radius + 1))
    return R >= win.max(axis=(2, 3))


def harris_corners(R, rel_threshold=0.01, nms_radius=1, border=0, max_corners=None):
    """Steps 4 and 5. Corner positions (N, 2) as (x, y), strongest first, and their R values.

    rel_threshold : keep R > rel_threshold * max(R); relative, so it does not depend on the
                    image's brightness range (R grows with the 4th power of the contrast)
    nms_radius    : neighbourhood radius for non-maximum suppression
    border        : drop corners closer than this to the image edge
    max_corners   : keep at most this many, the strongest ones
    """
    keep = (R > rel_threshold * R.max()) & nonmax_suppression(R, nms_radius)
    if border > 0:
        keep[:border, :] = keep[-border:, :] = False
        keep[:, :border] = keep[:, -border:] = False
    ys, xs = np.nonzero(keep)
    scores = R[ys, xs]
    order = np.argsort(-scores, kind="stable")
    if max_corners is not None:
        order = order[:max_corners]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float64), scores[order]


def detect_harris(img, sigma_d=1.0, sigma_i=2.0, k=0.04, rel_threshold=0.01,
                  nms_radius=1, border=None, max_corners=None, window="gaussian"):
    """All five steps. Returns (xy, scores): (N, 2) corner positions (x, y) and their R."""
    gray = to_gray_float(img)
    ix, iy = image_gradients(gray, sigma_d)
    sxx, syy, sxy = structure_tensor(ix, iy, sigma_i, window)
    R = harris_response(sxx, syy, sxy, k)
    if border is None:
        border = int(np.ceil(3 * sigma_i))  # where the window starts to reach past the edge
    return harris_corners(R, rel_threshold, nms_radius, border, max_corners)


if __name__ == "__main__":
    import argparse
    import cv2

    p = argparse.ArgumentParser(description="Detect Harris corners and draw them.")
    p.add_argument("image")
    p.add_argument("-o", "--out", default="harris_out.png")
    p.add_argument("--sigma-d", type=float, default=1.0)
    p.add_argument("--sigma-i", type=float, default=2.0)
    p.add_argument("-k", type=float, default=0.04)
    p.add_argument("--rel-threshold", type=float, default=0.01)
    p.add_argument("--max-corners", type=int, default=None)
    a = p.parse_args()

    img = cv2.imread(a.image)
    xy, _ = detect_harris(img, a.sigma_d, a.sigma_i, a.k, a.rel_threshold, max_corners=a.max_corners)
    for x, y in xy.astype(int):
        cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), 1)
    cv2.imwrite(a.out, img)
    print(f"{len(xy)} corners -> {a.out}")
