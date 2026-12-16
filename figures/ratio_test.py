"""Figure: what the ratio test separates.

For one image and its test copies (downscaled 1.5x / 2x / 3x, rotated 15 / 30 / 90 deg, from
test_pairs.py), every key-point of the original is matched to its nearest neighbour in the copy
with the ratio test off. Each match is scored as correct or not against the known transform, and
its distance ratio d1 / d2 is recorded.

  left:  histogram of d1 / d2 for correct and incorrect matches, thresholds 0.6 / 0.75 / 0.9 marked
  right: precision and recall at each threshold
         precision = correct kept / all kept
         recall    = correct kept / correct nearest-neighbour matches with the test off
         (recall is relative to what the matcher can find at all, not to every true
          correspondence in the image)

    python figures/ratio_test.py                       # synthetic test image
    python figures/ratio_test.py --image frames/frame_000.jpg

Writes <out>.png and <out>.json (every number in the figure).
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (PercentFormatter)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pano.sift_descriptor import sift_features          # noqa: E402
from pano.matching import two_nearest                    # noqa: E402
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES  # noqa: E402

THRESHOLDS = (0.6, 0.75, 0.9)
CORRECT, WRONG = "#2a78d6", "#eb6834"   # categorical slots 1 and 2 (blue, orange)
PRECISION, RECALL = "#1baf7a", "#eda100"  # slots 3 and 4 (aqua, yellow); low contrast -> direct labels
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def synthetic_image(seed=1, size=(480, 640)):
    """Rectangles and discs of random size and gray level on a flat background."""
    rng = np.random.default_rng(seed)
    h, w = size
    g = np.full(size, 120, np.uint8)
    for _ in range(200):
        x, y = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        if rng.random() < 0.5:
            cv2.rectangle(g, (x, y), (x + int(rng.integers(6, 60)), y + int(rng.integers(6, 60))),
                          int(rng.integers(20, 235)), -1)
        else:
            cv2.circle(g, (x, y), int(rng.integers(3, 30)), int(rng.integers(20, 235)), -1)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def collect(gray):
    """d1/d2 ratio and correctness of every nearest-neighbour match, over all test copies."""
    xa, da = sift_features(gray)
    ratios, correct, pair = [], [], []
    copies = [(f"down {f}x", *downscaled_copy(gray, f)) for f in FACTORS] + \
             [(f"rot {a}", *rotated_copy(gray, a)) for a in ANGLES]
    for name, img, T in copies:
        xb, db = sift_features(img)
        idx, d1, d2 = two_nearest(da, db)
        matches = np.stack([np.arange(len(idx)), idx], axis=1)
        ratios.append(d1 / np.maximum(d2, 1e-12))
        correct.append(correct_matches(xa, xb, matches, T))
        pair += [name] * len(idx)
    return np.concatenate(ratios), np.concatenate(correct), np.array(pair)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(ratios, correct, out_png):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    bins = np.linspace(0, 1, 41)

    # left: distribution of d1/d2
    ax1.hist(ratios[correct], bins, color=CORRECT, alpha=0.35, linewidth=0)
    ax1.hist(ratios[correct], bins, histtype="step", color=CORRECT, linewidth=2, label="correct")
    ax1.hist(ratios[~correct], bins, color=WRONG, alpha=0.35, linewidth=0)
    ax1.hist(ratios[~correct], bins, histtype="step", color=WRONG, linewidth=2, label="incorrect")
    top = ax1.get_ylim()[1]
    for t in THRESHOLDS:
        ax1.axvline(t, color=MUTED, linestyle="--", linewidth=1)
        ax1.text(t, top, f" {t}", color=MUTED, fontsize=8, va="top", ha="left")
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("distance ratio  d1 / d2", color=INK, fontsize=10)
    ax1.set_ylabel("matches", color=INK, fontsize=10)
    ax1.set_title("Nearest-neighbour matches by distance ratio", color=INK, fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=9, labelcolor=INK)
    style(ax1)

    # counts kept at each threshold, for precision and recall
    t = np.linspace(0.3, 1.0, 141)
    kept_ok = [(ratios[correct] < x).sum() for x in t]
    kept_bad = [(ratios[~correct] < x).sum() for x in t]

    # right: precision and recall
    ok_arr, bad_arr = np.array(kept_ok, float), np.array(kept_bad, float)
    prec = np.divide(ok_arr, ok_arr + bad_arr, out=np.full_like(ok_arr, np.nan), where=ok_arr + bad_arr > 0)
    rec = ok_arr / max(correct.sum(), 1)
    ax2.plot(t, prec, color=PRECISION, linewidth=2)
    ax2.plot(t, rec, color=RECALL, linewidth=2)
    ax2.text(t[-1], prec[-1], " precision", color=INK, fontsize=9, va="center")
    ax2.text(t[-1], rec[-1], " recall", color=INK, fontsize=9, va="center")
    for x in THRESHOLDS:
        ax2.axvline(x, color=MUTED, linestyle="--", linewidth=1)
        ok, bad = (ratios[correct] < x).sum(), (ratios[~correct] < x).sum()
        p, r = ok / max(ok + bad, 1), ok / max(correct.sum(), 1)
        # the higher of the two gets its label above, the lower one below, so they never cross
        hi, lo = (8, -12) if p >= r else (-12, 8)
        for v, c, dy in ((p, PRECISION, hi), (r, RECALL, lo)):
            ax2.plot([x], [v], "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=2, zorder=4)
            ax2.annotate(f"{v:.0%}", (x, v), textcoords="offset points", xytext=(4, dy),
                         color=INK, fontsize=8)
    ax2.set_xlim(0.3, 1.14)
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks([0.3, 0.6, 0.75, 0.9, 1.0])
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_xlabel("ratio threshold", color=INK, fontsize=10)
    ax2.set_title("Precision and recall", color=INK, fontsize=11, loc="left")
    style(ax2)

    fig.savefig(out_png, dpi=200, facecolor="white")


def summary(ratios, correct, pair):
    rows = []
    for t in (None,) + THRESHOLDS:
        keep = np.ones(len(ratios), bool) if t is None else ratios < t
        rows.append(dict(threshold="off" if t is None else t, kept=int(keep.sum()),
                         correct=int((keep & correct).sum()),
                         precision=float((keep & correct).sum() / max(keep.sum(), 1)),
                         recall=float((keep & correct).sum() / max(correct.sum(), 1))))
    return dict(n_matches=int(len(ratios)), n_correct=int(correct.sum()),
                median_ratio_correct=float(np.median(ratios[correct])),
                median_ratio_incorrect=float(np.median(ratios[~correct])),
                pairs=sorted(set(pair.tolist())), thresholds=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--image", default=None, help="gray or color image; default: synthetic test image")
    p.add_argument("-o", "--out", default=os.path.join(ROOT, "figures", "ratio_test"),
                   help="output path without extension")
    a = p.parse_args()

    gray = synthetic_image() if a.image is None else cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    ratios, correct, pair = collect(gray)
    plot(ratios, correct, a.out + ".png")
    s = summary(ratios, correct, pair)
    s["image"] = a.image or "synthetic (seed 1)"
    with open(a.out + ".json", "w") as f:
        json.dump(s, f, indent=2)
    for r in s["thresholds"]:
        print(f"ratio {str(r['threshold']):>4}: kept {r['kept']:4d}, correct {r['correct']:4d}, precision {r['precision']:.0%}, recall {r['recall']:.0%}")
    print(f"-> {a.out}.png, {a.out}.json")


if __name__ == "__main__":
    main()
