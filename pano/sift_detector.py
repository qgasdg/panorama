"""SIFT key-point detector, baseline version: scale space, difference of Gaussians, 26-neighbour
extrema above a contrast threshold.

    1. Gaussian scale space over several octaves              -> gaussian_scale_space
    2. differences of adjacent Gaussian images (DoG)          -> difference_of_gaussians
    3. extrema among the 26 neighbours in space and scale     -> local_extrema_3d
    4. contrast threshold |D| > threshold                     -> detect_sift (in local_extrema_3d)

Optional, off by default: edge-response rejection with the Hessian ratio (Lowe 2004, sec. 4.1)
                                                             -> edge_like, detect_sift(edge_ratio=10)

Not implemented: sub-pixel / sub-scale refinement by a quadratic fit, doubling the input image
before the first octave.

Scales follow Lowe (2004): s intervals per octave, k = 2^(1/s), s + 3 Gaussian images and
s + 2 DoG images per octave, base scale sigma0 = 1.6, the input assumed already blurred by 0.5.
"""
import numpy as np

from .filters import gaussian_blur
from .harris import to_gray_float


def octave_sigmas(s=3, sigma0=1.6):
    """Total blur of each of the s + 3 Gaussian images of an octave, in that octave's pixels."""
    k = 2.0 ** (1.0 / s)
    return sigma0 * k ** np.arange(s + 3)


def gaussian_scale_space(gray, n_octaves=None, s=3, sigma0=1.6, assumed_blur=0.5, min_size=16):
    """Step 1. List of octaves; each octave is an array (s + 3, H_o, W_o) of Gaussian images.

    Each image is blurred from the previous one by the increment sqrt(sigma_i^2 - sigma_{i-1}^2),
    since blurring by a then b equals one blur by sqrt(a^2 + b^2). The next octave starts from the
    image with twice the base blur (index s), taking every second pixel, so its blur in its own
    pixels is sigma0 again.
    n_octaves=None keeps halving while the shorter side stays at least `min_size`.
    """
    if n_octaves is None:
        n_octaves = max(1, int(np.floor(np.log2(min(gray.shape) / min_size))) + 1)
    sig = octave_sigmas(s, sigma0)
    base = gaussian_blur(gray, np.sqrt(max(sigma0 ** 2 - assumed_blur ** 2, 0.01)))
    octaves = []
    for _ in range(n_octaves):
        imgs = [base]
        for i in range(1, s + 3):
            imgs.append(gaussian_blur(imgs[-1], np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2)))
        octave = np.stack(imgs)
        octaves.append(octave)
        base = octave[s][::2, ::2]
    return octaves


def difference_of_gaussians(octaves):
    """Step 2. For each octave, (s + 2, H_o, W_o) differences of adjacent Gaussian images."""
    return [o[1:] - o[:-1] for o in octaves]


def local_extrema_3d(dog, threshold, border=5):
    """Steps 3 and 4. (layer, y, x) of DoG samples that are larger than all 26 neighbours, or
    smaller than all of them, and whose |D| exceeds `threshold`. Only the inner layers
    1 .. s can be tested, because the first and last have no neighbour on one side in scale.
    """
    L, H, W = dog.shape
    b = max(border, 1)
    c = dog[1:L - 1, b:H - b, b:W - b]
    is_max = c > threshold
    is_min = c < -threshold
    for dl in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dl == dy == dx == 0:
                    continue
                n = dog[1 + dl:L - 1 + dl, b + dy:H - b + dy, b + dx:W - b + dx]
                is_max &= c > n
                is_min &= c < n
    layer, y, x = np.nonzero(is_max | is_min)
    return np.stack([layer + 1, y + b, x + b], axis=1)


def edge_like(dog, e, r):
    """Optional step (Lowe 2004, sec. 4.1). For each extremum e = (layer, y, x): True if it lies on an
    edge. On an edge the DoG surface bends strongly across it and hardly along it, so the 2x2 Hessian
    has one large and one small eigenvalue. With r the largest ratio allowed between them, a point is
    kept only if Tr(H)^2 / Det(H) < (r + 1)^2 / r and Det(H) > 0; no eigenvalue is computed.
    """
    l, y, x = e.T
    c = dog[l, y, x]
    dxx = dog[l, y, x + 1] + dog[l, y, x - 1] - 2 * c
    dyy = dog[l, y + 1, x] + dog[l, y - 1, x] - 2 * c
    dxy = (dog[l, y + 1, x + 1] - dog[l, y + 1, x - 1] - dog[l, y - 1, x + 1] + dog[l, y - 1, x - 1]) / 4
    tr, det = dxx + dyy, dxx * dyy - dxy ** 2
    return (det <= 0) | (tr ** 2 * r >= (r + 1) ** 2 * det)


def detect_sift(img, n_octaves=None, s=3, sigma0=1.6, contrast_threshold=0.03, border=5,
                return_pyramid=False, edge_ratio=None):
    """All steps. Returns (xy, info).

    xy   : (N, 2) key-point positions (x, y) in the input image's pixels
    info : dict of (N,) arrays — "octave", "layer" (DoG index), "sigma" (scale in input pixels),
           "response" (DoG value), and "ox", "oy" (integer position inside the octave)
    contrast_threshold applies to |D| with the image in [0, 1]. Lowe used 0.03 after sub-pixel
    refinement; without refinement the sampled |D| is a little lower than the true peak.
    edge_ratio: None (the lecture's detector) or r of edge_like; Lowe uses 10.
    With return_pyramid=True also returns (gaussians, dogs) for the descriptor and for plots.
    """
    gray = to_gray_float(img)
    gaussians = gaussian_scale_space(gray, n_octaves, s, sigma0)
    dogs = difference_of_gaussians(gaussians)
    sig = octave_sigmas(s, sigma0)
    parts = []
    for o, dog in enumerate(dogs):
        e = local_extrema_3d(dog, contrast_threshold, border)
        if edge_ratio is not None and len(e):
            e = e[~edge_like(dog, e, edge_ratio)]
        if len(e) == 0:
            continue
        layer, oy, ox = e[:, 0], e[:, 1], e[:, 2]
        step = 2 ** o  # pixel (i) of octave o sits at (i * 2^o) of the input: decimation by [::2]
        parts.append(dict(octave=np.full(len(e), o), layer=layer, ox=ox, oy=oy,
                          x=ox * step, y=oy * step,
                          # a DoG layer between Gaussians i and i+1 is taken at sigma_i
                          sigma=sig[layer] * step,
                          response=dog[layer, oy, ox]))
    keys = ["octave", "layer", "ox", "oy", "x", "y", "sigma", "response"]
    info = {k: (np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)) for k in keys}
    xy = np.stack([info.pop("x"), info.pop("y")], axis=1).astype(np.float64)
    if return_pyramid:
        return xy, info, (gaussians, dogs)
    return xy, info


if __name__ == "__main__":
    import argparse
    import cv2

    p = argparse.ArgumentParser(description="Detect SIFT key-points and draw them with their scale.")
    p.add_argument("image")
    p.add_argument("-o", "--out", default="sift_out.png")
    p.add_argument("--octaves", type=int, default=None)
    p.add_argument("-s", type=int, default=3)
    p.add_argument("--contrast-threshold", type=float, default=0.03)
    a = p.parse_args()

    img = cv2.imread(a.image)
    xy, info = detect_sift(img, a.octaves, a.s, contrast_threshold=a.contrast_threshold)
    for (x, y), sg in zip(xy, info["sigma"]):
        cv2.circle(img, (int(x), int(y)), max(2, int(round(2 * sg))), (0, 255, 0), 1)
    cv2.imwrite(a.out, img)
    print(f"{len(xy)} key-points over {int(info['octave'].max()) + 1 if len(xy) else 0} octaves -> {a.out}")
