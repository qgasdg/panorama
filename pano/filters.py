"""Basic image filters in NumPy: correlation, Gaussian blur, Sobel gradients.

All functions take and return float64 2-D arrays. Borders are handled by reflection
without repeating the edge pixel (NumPy "reflect", the same as OpenCV BORDER_REFLECT_101).
"""
import numpy as np


def correlate1d(img, kernel, axis):
    """Correlate `img` with a 1-D `kernel` along `axis` (0: vertical, 1: horizontal).

    out[i] = sum_t kernel[t] * img[i + t - r], with r = len(kernel) // 2.
    Correlation, not convolution: the kernel is not flipped. For a symmetric kernel the two
    are the same; for the derivative kernel [-1, 0, 1] this gives img[i+1] - img[i-1].
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros_like(img, dtype=np.float64)
    for t, k in enumerate(kernel):
        if k == 0:
            continue
        sl = [slice(None), slice(None)]
        sl[axis] = slice(t, t + n)
        out += k * padded[tuple(sl)]
    return out


def correlate_separable(img, kernel_y, kernel_x):
    """Correlate with the 2-D kernel outer(kernel_y, kernel_x), one axis at a time."""
    return correlate1d(correlate1d(img, kernel_y, axis=0), kernel_x, axis=1)


def gaussian_kernel1d(sigma, truncate=3.0):
    """Normalized 1-D Gaussian, cut at `truncate` * sigma on each side."""
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(img, sigma):
    """Gaussian blur; the 2-D Gaussian is separable, so two 1-D passes are enough."""
    g = gaussian_kernel1d(sigma)
    return correlate_separable(img, g, g)


def box_sum(img, size):
    """Unweighted sum over a size x size window (the "uniform" window in the lecture)."""
    ones = np.ones(size)
    return correlate_separable(img, ones, ones)


def bilinear_sample(img, xs, ys):
    """Values of `img` at real-valued positions (xs, ys), by bilinear interpolation.

    Pixel centres are at integer coordinates. Positions outside the image take the value of the
    nearest edge pixel. xs and ys can have any (matching) shape; the result has the same shape.
    """
    h, w = img.shape
    xs = np.clip(np.asarray(xs, dtype=np.float64), 0, w - 1)
    ys = np.clip(np.asarray(ys, dtype=np.float64), 0, h - 1)
    x0 = np.minimum(np.floor(xs).astype(int), w - 2)
    y0 = np.minimum(np.floor(ys).astype(int), h - 2)
    fx, fy = xs - x0, ys - y0
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


SOBEL_SMOOTH = np.array([1.0, 2.0, 1.0])
SOBEL_DERIV = np.array([-1.0, 0.0, 1.0])


def sobel_gradients(img):
    """(Ix, Iy) with the 3x3 Sobel filter: smooth along one axis, differentiate along the other.

    Ix is positive where the image gets brighter to the right, Iy where it gets brighter downward.
    """
    ix = correlate_separable(img, SOBEL_SMOOTH, SOBEL_DERIV)
    iy = correlate_separable(img, SOBEL_DERIV, SOBEL_SMOOTH)
    return ix, iy
