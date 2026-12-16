"""Figures of the report, drawn from results/ (run the experiments first).

    python report/make_figures.py      -> report/figures/
"""
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
BLUE, ORANGE, GREEN, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#333333", "#e4e4e4"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 7,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True})


def rows(exp, base="results"):
    with open(os.path.join(ROOT, base, exp, "table.json")) as f:
        return json.load(f)["rows"]


def read(path):
    img = cv2.imread(os.path.join(ROOT, path))
    if img is None:
        raise FileNotFoundError(path)
    return img


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220)
    plt.close(fig)


def write(name, img, width):
    k = width / img.shape[1]
    cv2.imwrite(os.path.join(OUT, name), cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


def bars(ax, groups, series, fmt, errs=None):
    """series: list of (label, values, colour)."""
    w = 0.8 / len(series)
    for k, (lab, v, c) in enumerate(series):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * w
        ax.bar(x, v, w * 0.92, color=c, label=lab, yerr=None if errs is None else errs[k],
               error_kw=dict(lw=0.8, capsize=2, ecolor=INK))
        for xi, vi, e in zip(x, v, np.zeros(len(v)) if errs is None else errs[k]):
            ax.annotate(fmt.format(vi), (xi, vi + e), ha="center", va="bottom", fontsize=6,
                        xytext=(0, 1), textcoords="offset points")
    ax.set_xticks(range(len(groups)), groups)


def e1a():
    r = {(x["detector"], x["pair"]): x for x in rows("E1a")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 1.9), constrained_layout=True)
    g = ["0-1", "1-2", "down 1.5x", "down 2.0x", "down 3.0x"]
    bars(a, g, [(n, [100 * r[d, p]["precision"] for p in g], c) for n, d, c in
                (("Harris", "harris", BLUE), ("SIFT", "sift", ORANGE))], "{:.0f}")
    a.set(title="Precision, all matches (%)", ylim=(0, 92)); a.legend(loc="upper left", ncols=2)
    g2 = [("0-1", "above"), ("1-2", "above"), ("0-1", "below"), ("1-2", "below")]
    bars(b, [f"{p}\n{z} y=400" for p, z in g2],
         [(n, [100 * r[d, p]["precision_" + z] for p, z in g2], c) for n, d, c in
          (("Harris", "harris", BLUE), ("SIFT", "sift", ORANGE))], "{:.0f}")
    b.set(title="Adjacent pairs, split at the railing (%)", ylim=(0, 100)); b.legend(loc="upper right", ncols=2)
    save(fig, "e1a.png")


def e1a_misses(count=5, top=385, bottom=665):
    """A few far misses near the railing: the point in frame 1, then its match and its true place in frame 0."""
    with open(os.path.join(ROOT, "results/E1a/e1a_far_misses.json")) as f:
        pts = np.array([[m["point_in_frame_1"], m["matched_in_frame_0"], m["expected_in_frame_0"]] for m in json.load(f)])
    f1, f0 = read("frames/set1/frame_001.jpg"), read("frames/set1/frame_000.jpg")
    edge = 25
    inside = np.all((pts[..., 0] > edge) & (pts[..., 0] < f0.shape[1] - edge) &
                    (pts[..., 1] > top + edge) & (pts[..., 1] < bottom - edge), axis=1) & (pts[:, 1, 1] >= 400)
    pts = pts[inside]
    # spread them out, so that the marks do not overlap: each time the point farthest from those chosen
    place = pts.reshape(len(pts), -1)
    gap = lambda a, b: min(np.linalg.norm(a.reshape(3, 2)[i] - b.reshape(3, 2)[j]) for i, j in ((0, 0), (1, 1), (1, 2), (2, 1), (2, 2)))
    chosen = [int(np.argmin(pts[:, 0, 0]))]
    while len(chosen) < count:
        chosen.append(int(np.argmax([min(gap(p, place[c]) for c in chosen) for p in place])))
    pts = pts[sorted(chosen, key=lambda c: pts[c, 0, 0])]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.45), constrained_layout=True)
    for ax, img, title in ((axes[0], f1, "Frame 1: five key points"),
                           (axes[1], f0, "Frame 0: where SIFT matched them (orange) and where they should be (green)")):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.set(title=title, xlim=(0, img.shape[1]), ylim=(bottom, top))
        ax.axis("off")

    def mark(ax, p, n, c):
        ax.plot(*p, "o", ms=12, mfc=c, mec="white", mew=1.2, zorder=5)
        ax.annotate(str(n), p, color="white", fontsize=8, weight="bold", ha="center", va="center_baseline", zorder=6)
    for n, (q, wrong, right) in enumerate(pts, 1):
        mark(axes[0], q, n, BLUE)
        axes[1].plot(*zip(wrong, right), color="white", lw=2.6); axes[1].plot(*zip(wrong, right), color=INK, lw=1.2, ls="--")
        mark(axes[1], right, n, "#0d7f55"); mark(axes[1], wrong, n, "#d24e1b")
    save(fig, "e1a_misses.png")


def e1b():
    r = {(x["study"], x["variant"], x["pair"]): x for x in rows("E1b")}
    g = ["down 1.5x", "down 2.0x", "down 3.0x", "rot 15", "rot 30", "rot 90"]
    fig, ax = plt.subplots(figsize=(7.1, 1.8), constrained_layout=True)
    bars(ax, g, [(n, [100 * r["add", v, p]["precision"] for p in g], c) for n, v, c in
                 (("lecture", "lecture baseline", BLUE),
                  ("+ peak interpolation", "+ orientation peak interpolation", ORANGE),
                  ("+ scale-proportional window", "+ scale-proportional window", GREEN))], "{:.0f}")
    ax.set(title="Precision (%), improvements added one at a time", ylim=(0, 118)); ax.legend(loc="upper left", ncols=3)
    save(fig, "e1b.png")


def e2():
    r = rows("E2")
    x = ["0.6", "0.75", "0.9", "off"]                # off keeps every match, as a ratio of 1 would
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.9, 1.7), constrained_layout=True)
    for p, c in (("0-1", BLUE), ("1-2", ORANGE)):
        q = {str(t["ratio"]): t for t in r if t["pair"] == p}
        a.plot(x, [q[k]["inliers"] for k in x], "o-", color=c, ms=4, lw=1.5, label=p)
        b.semilogy(x, [q[k]["iterations_needed"] for k in x], "o-", color=c, ms=4, lw=1.5)
    a.set(title="Inliers", xlabel="ratio", ylim=(0, 105)); a.legend(title=None, loc="lower left")
    b.axhline(500, color="#777777", lw=0.8, ls="--"); b.annotate("500", (3.15, 620), fontsize=6, ha="right")
    b.set(title="Iterations needed (log)", xlabel="ratio")
    save(fig, "e2.png")


def e3():
    r = [x for x in rows("E3")]
    get = lambda m, n, p, k: next(x[k] for x in r if x["model"] == m and bool(x["normalize"]) == n and x["pair"] == p)
    ser = [("4-point", "4-point", False, BLUE), ("4-point + norm.", "4-point", True, "#9cc3ee"),
           ("refit", "refit", False, ORANGE), ("refit + norm.", "refit", True, "#f6b79c")]
    fig, ax = plt.subplots(figsize=(3.3, 1.8), constrained_layout=True)
    g = ["0-1", "1-2"]
    bars(ax, g, [(l, [get(m, n, p, "error_mean") for p in g], c) for l, m, n, c in ser], "{:.2f}",
         errs=[[get(m, n, p, "error_std") for p in g] for _, m, n, _ in ser])
    ax.set(title="Check-point error (px), mean ± std, 200 seeds", ylim=(0, 4.7)); ax.legend(ncols=2, loc="upper center")
    save(fig, "e3.png")


def e4():
    r = rows("E4")
    fig, axes = plt.subplots(1, 2, figsize=(3.9, 1.75), constrained_layout=True, sharey=True)
    for ax, p in zip(axes, ("0-1", "1-2")):
        for tau, c in ((1, BLUE), (3, ORANGE), (10, GREEN)):
            q = [x for x in r if x["pair"] == p and x["tau"] == tau]
            ax.semilogy(range(3), [x["reproj_mean"] for x in q], "o-", color=c, ms=4, lw=1.5, label=f"τ = {tau}")
        ax.set_xticks(range(3), [20, 100, 500]); ax.set(title=f"Pair {p}: error (px, log)", xlabel="iterations")
    axes[1].legend()
    save(fig, "e4.png")


def e4_pano():
    """The same seed with 20 and 500 iterations."""
    a, b = read("results/E4/pano_iters_20.jpg"), read("results/E4/pano_iters_500.jpg")
    write("e4_pano.jpg", np.hstack([a, np.full((len(a), 40, 3), 255, np.uint8), b]), 1800)


def e6():
    """Two places where the bands differ: the sky at the 0-1 and 1-2 seams, and the near railing."""
    tiles = []
    for b in ("0", "10", "50", "200", "overlap", "lecture"):
        img = read(f"results/E6/pano_band_{b}.jpg")
        x = slice(1300, 1560)
        t = np.vstack([img[240:420, x], np.full((8, 260, 3), 255, np.uint8), img[625:865, x]])
        head = np.full((44, t.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{b} px" if b.isdigit() else b, (6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40, 40, 40), 2, cv2.LINE_AA)
        tiles += [np.vstack([head, t]), np.full((len(head) + len(t), 10, 3), 255, np.uint8)]
    write("e6.jpg", np.hstack(tiles[:-1]), 1600)


def e7():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.9, 1.8), constrained_layout=True)
    x = [0, 1, 2, 3]
    for lab, base, c in (("lecture", "results", BLUE), ("final", "results/final_settings", ORANGE)):
        r = rows("E7", base)
        a.plot(x, [t["inliers_mean"] for t in r], "o-", color=c, ms=4, lw=1.5, label=lab)
        b.errorbar(x, [t["accumulated_error_mean"] for t in r], [t["accumulated_error_std"] for t in r],
                   fmt="o-", color=c, ms=4, lw=1.5, capsize=2, elinewidth=0.8)
        for ax in (a, b):
            ax.set_xticks(x, [t["every"] for t in r]); ax.set_xlabel("frame interval")
    a.set(title="Inliers per pair", ylim=(0, 620)); a.legend(loc="lower left")
    b.set(title="Accumulated error (px)", ylim=(0, 14.5))
    save(fig, "e7.png")


def e8():
    """Both panoramas at the same height, each with its canvas size."""
    parts, h = [], 620
    for name, label in (("first", "reference: first"), ("middle", "reference: middle")):
        img = read(f"results/E8/pano_ref_{name}.jpg")
        small = cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
        head = np.full((56, small.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{label}, {img.shape[1]} x {img.shape[0]} px", (4, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.15,
                    (40, 40, 40), 2, cv2.LINE_AA)
        parts += [np.vstack([head, small]), np.full((h + 56, 24, 3), 255, np.uint8)]
    write("e8.jpg", np.hstack(parts[:-1]), 1900)


def e9():
    a, b = read("results/E9/pano_set2.jpg"), read("results/final_settings/E9/pano_set2.jpg")
    h = 620
    a, b = (cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h), interpolation=cv2.INTER_AREA) for i in (a, b))
    write("e9.jpg", np.hstack([a, np.full((h, 20, 3), 255, np.uint8), b]), 1800)


def e5():
    i = read("results/E5/e5_holes.png")
    write("e5.jpg", i, 1200)


def inputs():
    f = [read(f"frames/set1/frame_{k:03d}.jpg") for k in (2, 1, 0)]      # left to right in the scene
    gap = np.full((f[0].shape[0], 16, 3), 255, np.uint8)
    write("inputs.jpg", np.hstack([f[0], gap, f[1], gap, f[2]]), 1800)
    write("final.jpg", read("results/final/set1_sift_final/panorama.jpg"), 2000)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (inputs, e1a, e1a_misses, e1b, e2, e3, e4, e4_pano, e5, e6, e7, e8, e9):
        f()
    print("->", OUT)
