"""SIFT descriptor, baseline version as specified in the project:

    1. dominant orientation from a 36-bin gradient histogram     -> dominant_orientation
    2. a 16x16 window turned to that orientation                  -> rotated_patch
    3. 4x4 cells of 8-bin gradient histograms (128 numbers)       -> cell_histograms
    4. normalized to unit length                                  -> normalize

Each key-point is described on one smoothed image (a "level"): for SIFT key-points the Gaussian
image of their octave and layer, in that octave's pixels; for Harris corners one image blurred by
a fixed sigma at full resolution. The window is 16x16 pixels of that level, so a SIFT key-point
in octave o covers 16 * 2^o input pixels, while every Harris corner covers 16.

Not in this baseline (candidates for E1b, add one at a time): Gaussian weighting of the
gradients, extra key-points for secondary orientation peaks, interpolating the orientation peak
(added: interp_peak), a window size proportional to the scale inside an octave (added: scale_window), trilinear interpolation into the cell
histograms, clipping large entries at 0.2 and normalizing again.
"""
import numpy as np

from .filters import bilinear_sample, correlate1d, gaussian_blur
from .harris import to_gray_float

WINDOW = 16          # window side in level pixels
N_CELLS = 4          # cells per side
N_ORI_BINS = 36      # orientation histogram bins (10 degrees each)
N_DESC_BINS = 8      # bins per cell histogram (45 degrees each)
# E1b scale_window: the window is WINDOW level pixels at this blur and grows in proportion to the
# key-point's blur inside its octave. It is the blur of the lowest detection layer for the
# detector defaults (s = 3, sigma0 = 1.6), so no window is smaller than the baseline's: the three
# layers get 16, 20.2 and 25.4 pixels. With the middle layer as reference (12.7, 16, 20.2) the
# smaller windows of the lowest layer let more wrong matches through (E1b, rot 90: 87% vs 92%).
REF_SIGMA = 1.6 * 2 ** (1 / 3)

DIFF = np.array([-1.0, 0.0, 1.0])


def gradient_polar(img):
    """Gradient magnitude and angle (radians, in [0, 2 pi)) by central differences."""
    gx = correlate1d(img, DIFF, axis=1)
    gy = correlate1d(img, DIFF, axis=0)
    return np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), 2 * np.pi)


def dominant_orientation(level, xy, n_bins=N_ORI_BINS, window=WINDOW, interp_peak=False, scale=1.0):
    """Step 1. Angle (radians) of the highest bin of a magnitude-weighted histogram of gradient
    angles over the window x window pixels around each key-point. Returns (N,).

    Baseline (interp_peak=False): the centre of the highest bin, so the angle moves in steps of
    360 / n_bins = 10 degrees.
    E1b improvement (interp_peak=True): a parabola through the highest bin and its two neighbours
    (the histogram is circular), and the angle of its top (Lowe 2004, section 5).
    scale: the window side becomes round(window * scale) pixels (E1b scale_window; one value for
    all key-points of the call).
    """
    mag, ang = gradient_polar(level)
    h, w = level.shape
    window = max(int(round(window * scale)), 2)
    half = window // 2
    off = np.arange(-half, window - half)
    cx = np.round(xy[:, 0]).astype(int)
    cy = np.round(xy[:, 1]).astype(int)
    xs = np.clip(cx[:, None, None] + off[None, None, :], 0, w - 1)   # (N, 1, W)
    ys = np.clip(cy[:, None, None] + off[None, :, None], 0, h - 1)   # (N, W, 1)
    m, a = mag[ys, xs], ang[ys, xs]                                    # (N, W, W)
    b = np.minimum((a / (2 * np.pi) * n_bins).astype(int), n_bins - 1)
    n = len(xy)
    idx = np.arange(n)[:, None, None] * n_bins + b
    hist = np.bincount(idx.ravel(), weights=m.ravel(), minlength=n * n_bins).reshape(n, n_bins)
    k = np.argmax(hist, axis=1)
    offset = np.zeros(n)
    if interp_peak:
        rows = np.arange(n)
        left, centre, right = hist[rows, (k - 1) % n_bins], hist[rows, k], hist[rows, (k + 1) % n_bins]
        denom = left - 2 * centre + right            # < 0 at a strict peak, 0 when all three are equal
        ok = denom < 0
        offset[ok] = 0.5 * (left[ok] - right[ok]) / denom[ok]   # in (-0.5, 0.5) bins
    return np.mod((k + 0.5 + offset) * (2 * np.pi / n_bins), 2 * np.pi)


def rotated_patch(level, xy, theta, window=WINDOW, scale=1.0):
    """Step 2. For each key-point, a (window + 2) x (window + 2) patch of `level` sampled on a
    grid centred on the key-point and turned by `theta`, so that the patch's x axis points along
    the dominant orientation. One extra row and column on each side lets the gradient of the
    inner window x window be taken by central differences. Returns (N, window + 2, window + 2).
    scale: spacing of the grid in level pixels (E1b scale_window). The patch keeps window x window
    samples, so it covers window * scale level pixels.
    """
    half = (window + 1) / 2.0
    u = (np.arange(window + 2) - half + 0.5) * scale  # -8.5 .. 8.5 for window 16, scale 1
    uu, vv = np.meshgrid(u, u)                       # uu along patch x, vv along patch y
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    xs = xy[:, 0, None, None] + c * uu - s * vv
    ys = xy[:, 1, None, None] + s * uu + c * vv
    return bilinear_sample(level, xs, ys)


def cell_histograms(patches, n_cells=N_CELLS, n_bins=N_DESC_BINS):
    """Step 3. Gradients of the inner window of each patch, binned by angle into an n_bins
    histogram per cell of an n_cells x n_cells grid, weighted by magnitude. Returns
    (N, n_cells * n_cells * n_bins), cells in row-major order, angles relative to the patch.
    """
    gx = patches[:, 1:-1, 2:] - patches[:, 1:-1, :-2]
    gy = patches[:, 2:, 1:-1] - patches[:, :-2, 1:-1]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), 2 * np.pi)
    n, win, _ = mag.shape
    cell_size = win // n_cells
    rows = np.arange(win) // cell_size
    cell = rows[:, None] * n_cells + rows[None, :]                    # (win, win)
    b = np.minimum((ang / (2 * np.pi) * n_bins).astype(int), n_bins - 1)
    per_kp = n_cells * n_cells * n_bins
    idx = np.arange(n)[:, None, None] * per_kp + cell[None] * n_bins + b
    return np.bincount(idx.ravel(), weights=mag.ravel(), minlength=n * per_kp).reshape(n, per_kp)


def normalize(desc, eps=1e-12):
    """Step 4. Scale each descriptor to unit length."""
    return desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), eps)


def describe_on_level(level, xy, interp_peak=False, scale=1.0):
    """Steps 1-4 for key-points `xy` (N, 2) given in the pixels of one level image.
    Options (E1b improvements, all off in the baseline) are passed on to the steps.
    Returns (desc (N, 128), theta (N,))."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros((0, N_CELLS * N_CELLS * N_DESC_BINS)), np.zeros(0)
    theta = dominant_orientation(level, xy, interp_peak=interp_peak, scale=scale)
    desc = normalize(cell_histograms(rotated_patch(level, xy, theta, scale=scale)))
    return desc, theta


def describe_sift_keypoints(info, pyramid, scale_window=False, **options):
    """Descriptors for the output of detect_sift(..., return_pyramid=True).

    Each key-point is described on the Gaussian image of its octave and layer, at its position
    inside the octave. Returns (desc (N, 128), theta (N,)) in the order of the key-points.

    Baseline: the window is WINDOW pixels of the octave for every layer, so key-points on the
    three layers of one octave, whose scales differ by up to 2^(2/3), get the same window.
    scale_window=True (E1b): the window side is WINDOW * sigma / REF_SIGMA octave pixels, sigma
    being the key-point's blur inside its octave, so the window follows the key-point's scale
    (Lowe 2004, section 6.1: the descriptor is sampled relative to the key-point scale).
    """
    gaussians, _ = pyramid
    n = len(info["octave"])
    desc = np.zeros((n, N_CELLS * N_CELLS * N_DESC_BINS))
    theta = np.zeros(n)
    octv, layer = info["octave"].astype(int), info["layer"].astype(int)
    for o, l in sorted(set(zip(octv.tolist(), layer.tolist()))):
        m = (octv == o) & (layer == l)
        xy_o = np.stack([info["ox"][m], info["oy"][m]], axis=1)
        scale = 1.0
        if scale_window:
            scale = float(info["sigma"][m][0]) / 2 ** o / REF_SIGMA   # the key-point's blur in octave pixels
        desc[m], theta[m] = describe_on_level(gaussians[o][l], xy_o, scale=scale, **options)
    return desc, theta


def describe_fixed_scale(img, xy, sigma=1.6, interp_peak=False):
    """Descriptors for key-points without a scale (Harris): every one is described on the input
    blurred by the same `sigma`, at full resolution. sigma=1.6 matches the first level of the
    SIFT scale space, so both detectors use the same window at the finest scale.
    interp_peak: the E1b orientation improvement (scale_window does not apply: no scale)."""
    level = gaussian_blur(to_gray_float(img), sigma)
    return describe_on_level(level, xy, interp_peak=interp_peak)


def sift_features(img, descriptor=None, **detector_kwargs):
    """SIFT detector + descriptor. Returns (xy (N, 2), desc (N, 128)).
    descriptor: dict of descriptor options (E1b improvements), e.g. {"interp_peak": True,
    "scale_window": True}."""
    from .sift_detector import detect_sift
    xy, info, pyramid = detect_sift(img, return_pyramid=True, **detector_kwargs)
    desc, _ = describe_sift_keypoints(info, pyramid, **(descriptor or {}))
    return xy, desc


def harris_features(img, descriptor=None, desc_sigma=1.6, **detector_kwargs):
    """Harris detector + SIFT descriptor at a fixed scale. Returns (xy (N, 2), desc (N, 128)).
    descriptor: same dict as sift_features; only interp_peak applies (Harris points have no scale,
    so scale_window is ignored)."""
    from .harris import detect_harris
    xy, _ = detect_harris(img, **detector_kwargs)
    desc, _ = describe_fixed_scale(img, xy, desc_sigma, interp_peak=(descriptor or {}).get("interp_peak", False))
    return xy, desc
