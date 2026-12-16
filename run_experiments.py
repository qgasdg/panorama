#!/usr/bin/env python3
"""run_experiments.py — runs the comparison experiments E1a-E9 of the term project, and the final
panorama, each with one command-line flag.

    python run_experiments.py --exp E4               # one experiment
    python run_experiments.py --exp all              # every experiment whose data is present
    python run_experiments.py --exp final --detector sift --descriptor final --refit --band 50
                                                     # the final panorama with chosen settings

Each run writes results/<exp>/: table.json (every number, with the settings used), table.md (the
same table for the report) and the figures. Every number in the report comes from these files.

Pipeline settings (apply to every experiment, except the one setting an experiment varies):
    --set set1 | set2      frames/<set>/frame_*.jpg (E9 always uses set2)
    --detector sift|harris
    --descriptor lecture   lecture | interp (orientation peak interpolation only) | final (the E1b
                           improvements: peak interpolation and scale-proportional window; Harris
                           takes only the first)
    --ratio 0.75 | off     ratio test threshold
    --iters 500 --tau 3    RANSAC iterations and inlier threshold (px)
    --refit --normalize    off by default: the lecture's 4-point model, without normalization
    --reference middle     first | middle | an index
    --band lecture         blending: lecture (0.5 over the overlap) | overlap | width in px
    --seed 0
    --results results      output folder

Data the experiments read besides the frames:
    checkpoints/<set>.json        hand-marked check points {"0-1": [[x, y, x', y'], ...], ...}
                                  (E1a adjacent pairs, E3, E4, E9)
    frames/set1_e7_every<N>/      frames every N = 5 / 15 / 30 / 60 (E7), all from videos/set1_e7.mp4:
                                  frames 213-393 of videos/set1_full.mov (181 frames), cut so that
                                  every interval keeps the same first and last frame:
                                    ffmpeg -i videos/set1_full.mov -vf "select=between(n\\,213\\,393),
                                      setpts=N/FRAME_RATE/TB" -c:v libx264 -preset slow -crf 14
                                      -pix_fmt yuv420p -an videos/set1_e7.mp4
    checkpoints/set1_e7.json      {"first-last": [[x, y, x', y'], ...]} between the first and the
                                  last frame of those folders (E7 accumulated error)
An experiment whose data is missing says what to make and stops; it does not invent numbers.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from pano.harris import to_gray_float                                        # noqa: E402
from pano.sift_descriptor import sift_features, harris_features              # noqa: E402
from pano.matching import match_descriptors                                  # noqa: E402
from pano.homography import transfer_error, dlt_homography                   # noqa: E402
from pano.ransac import ransac_homography, iterations_needed                 # noqa: E402
from pano.chaining import chain_to_reference, pair_homographies, stretch, reference_index  # noqa: E402
from pano.warping import canvas_for, inverse_warp, forward_warp, holes       # noqa: E402
from pano.blending import alpha_map, blend                                   # noqa: E402
from pano.filters import box_sum                                             # noqa: E402
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
SEEDS = list(range(10))                       # repeated runs of E4: the spec asks for "variance over 10 runs"
MANY_SEEDS = list(range(200))                 # E3, E7 compare means that differ by under 1 px: with 10 seeds
                                              # the ranking changed from run to run (standard error ~ std / sqrt(n))
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd1", "#6b6a64"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
FEATURES = {"sift": sift_features, "harris": harris_features}
E6_BANDS = [0, 10, 50, 200, "overlap", "lecture"]
E7_EVERY = [5, 15, 30, 60]
RAILING_Y = 400                               # E1a: the near railing lies below this row in Set 1 (y, px)
FAR_MISS = 60.0                               # E1a: error (px) beyond any parallax in Set 1
SET2_NEAR = [3, 4]                            # E9: which points of checkpoints/set2.json lie on the near railing


# ----------------------------------------------------------------------------------- data

def frame_files(folder):
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    return files


def load_frames(folder):
    files = frame_files(folder)
    if not files:
        raise MissingData(f"no frames in {os.path.relpath(folder, ROOT)}")
    return [cv2.imread(f) for f in files]


def load_checkpoints(name):
    """checkpoints/<name>.json -> {"0-1": (5, 4) array of x, y, x', y'}, or None if absent."""
    path = os.path.join(ROOT, "checkpoints", f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return {k: np.asarray(v, dtype=np.float64).reshape(-1, 4) for k, v in data.items()}


class MissingData(Exception):
    pass


_cache = {}


def features(images, detector, tag, descriptor=None):
    """(xy, desc) per frame, computed once per run for each frame set, detector and descriptor."""
    key = (tag, detector, json.dumps(descriptor or {}, sort_keys=True))
    if key not in _cache:
        _cache[key] = [FEATURES[detector](im, descriptor=descriptor) for im in images]
    return _cache[key]


def ransac_args(cfg, **over):
    a = dict(n_iters=cfg.iters, tau=cfg.tau, refit=cfg.refit, normalize=cfg.normalize, seed=cfg.seed)
    a.update(over)
    return a


def reprojection_error(H_i_from_next, cp):
    """Spec 2.3: mean distance between H applied to the check points of the first frame of the
    pair and the points marked in the second. pair[i] maps frame i+1 to i, so the first frame's
    points go through its inverse."""
    return float(transfer_error(np.linalg.inv(H_i_from_next), cp[:, :2], cp[:, 2:]).mean())


def to_uint8(img):
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------- output

def out_dir(exp):
    d = os.path.join(RESULTS, exp)
    os.makedirs(d, exist_ok=True)
    return d


def fmt(v):
    if isinstance(v, float):
        if not np.isfinite(v):
            return "-"
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def write_table(exp, rows, cfg, notes=""):
    d = out_dir(exp)
    meta = {"experiment": exp, "settings": vars(cfg), "notes": notes,
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(d, "table.json"), "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1, default=float)
    cols = list(dict.fromkeys(k for r in rows for k in r))      # every column of every row, in order
    lines = [f"# {exp}", "", notes, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    with open(os.path.join(d, "table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print(f"-> {os.path.relpath(d, ROOT)}/table.json, table.md")


def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK, fontsize=10)


def save_fig(fig, exp, name):
    path = os.path.join(out_dir(exp), name)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"-> {os.path.relpath(path, ROOT)}")


def grouped_bars(ax, groups, series, values, fmt_label="{:.0f}"):
    """values[s][g]; one colour per series, in fixed order."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for k, s in enumerate(series):
        v = np.asarray(values[s], dtype=float)
        bars = ax.bar(x + (k - (n - 1) / 2) * w, v, w * 0.92, color=COLORS[k % len(COLORS)], label=str(s))
        for b, val in zip(bars, v):
            if np.isfinite(val):
                ax.annotate(fmt_label.format(val), (b.get_x() + b.get_width() / 2, b.get_height()),
                            textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)


def save_image(exp, name, img):
    path = os.path.join(out_dir(exp), name)
    cv2.imwrite(path, to_uint8(img))
    print(f"-> {os.path.relpath(path, ROOT)}")


# ----------------------------------------------------------------------------------- pipeline

def run_pipeline(images, cfg, tag, **over):
    """Detection to chaining for one frame set. Returns (pair H list, RANSAC results, chained H)."""
    o = dict(ratio=cfg.ratio_value, reference=cfg.reference, detector=cfg.detector)
    o.update({k: v for k, v in over.items() if k in o})
    feats = features(images, o["detector"], tag, cfg.descriptor_opts)
    ra = ransac_args(cfg, **{k: v for k, v in over.items() if k not in o})
    pair, res = pair_homographies(feats, ratio=o["ratio"], **ra)
    return pair, res, chain_to_reference(pair, o["reference"])


def warp_all(images, Hs, interp="bilinear"):
    offset, shape = canvas_for(Hs, [im.shape for im in images])
    warped = [inverse_warp(im.astype(np.float64), offset @ H, shape, interp=interp) for im, H in zip(images, Hs)]
    return warped, offset, shape


def blend_sequence(warped, band):
    """Blend warped frames in order, as pano.blending.composite does. Also returns, for each step,
    the two images and masks that were blended (for the E6 measures)."""
    pano, mask = warped[0]
    steps = []
    for img, m in warped[1:]:
        steps.append((pano, mask, img, m))
        pano, mask = blend(pano, mask, img, m, band)
    return pano, mask, steps


# ----------------------------------------------------------------------------------- E1a

def save_far_misses(img_a, img_b, pa, pb, expected, miss):
    """Both frames side by side, each wrong match circled in one colour, and the coordinates as JSON (E1a)."""
    with open(os.path.join(out_dir("E1a"), "e1a_far_misses.json"), "w") as f:
        json.dump([dict(point_in_frame_1=np.round(q, 1).tolist(), matched_in_frame_0=np.round(p, 1).tolist(),
                        expected_in_frame_0=np.round(e, 1).tolist())
                   for p, q, e in zip(pa[miss], pb[miss], expected[miss])], f, indent=1)
    a, b = img_a.copy(), img_b.copy()
    rng = np.random.default_rng(0)
    for p, q in zip(pa[miss], pb[miss]):
        col = tuple(int(v) for v in rng.integers(60, 255, 3))
        cv2.circle(a, tuple(int(v) for v in p), 7, col, 3)
        cv2.circle(b, tuple(int(v) for v in q), 7, col, 3)
    cv2.imwrite(os.path.join(out_dir("E1a"), "e1a_far_misses.jpg"), np.hstack([a, b]))


def railing_split(dst, err, ok):
    """Matches above and below the top of the near railing. Parallax moves right matches there off the
    check-point H by up to about 35 px (checkpoints/set1_foreground.json), so a miss over FAR_MISS is a
    wrong match."""
    far = dst[:, 1] < RAILING_Y
    out = {}
    for name, part in (("above", far), ("below", ~far)):
        out["matches_" + name] = int(part.sum())
        out["precision_" + name] = float(ok[part].mean()) if part.any() else np.nan
    for name, part in (("above", far), ("below", ~far)):
        out["far_miss_" + name] = float(np.mean(err[part] > FAR_MISS)) if part.any() else np.nan
    return out


def exp_e1a(cfg):
    """Harris (fixed scale) vs SIFT, both with our descriptor."""
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    cps = load_checkpoints(cfg.set)
    rows = []
    for det in ("harris", "sift"):
        feats = features(images, det, cfg.set, cfg.descriptor_opts)
        for i in range(len(images) - 1):
            (xa, da), (xb, db) = feats[i], feats[i + 1]
            m, _ = match_descriptors(db, da, cfg.ratio_value)       # frame i+1 queried in frame i
            src, dst = xb[m[:, 0]], xa[m[:, 1]]
            key = f"{i}-{i + 1}"
            row = dict(detector=det, pair=key, kp_a=len(xa), kp_b=len(xb), matches=len(m))
            if cps and key in cps:
                # truth independent of the algorithm: H through the hand-marked check points
                H_truth = dlt_homography(cps[key][:, 2:], cps[key][:, :2], normalize=True)
                err = transfer_error(H_truth, src, dst)
                ok = err < cfg.truth_tol
                row.update(correct=int(ok.sum()), precision=float(ok.mean()) if len(ok) else np.nan,
                           truth=f"check-point H, {cfg.truth_tol} px",
                           # how far the misses are: a few px (truth H or key-point position) or far (wrong match)
                           median_error=float(np.median(err)), within_10px=float(np.mean(err < 10)))
                row.update(railing_split(dst, err, ok))
                if det == "sift" and i == 0:
                    hom = np.c_[src, np.ones(len(src))] @ H_truth.T
                    save_far_misses(images[i], images[i + 1], dst, src, hom[:, :2] / hom[:, 2:], err > FAR_MISS)
            else:
                r = ransac_homography(src, dst, **ransac_args(cfg, refit=True))
                row.update(correct=r.n_inliers, precision=r.inlier_ratio, truth="RANSAC inliers (no check points)")
            rows.append(row)

        gray = cv2.cvtColor(images[len(images) // 2], cv2.COLOR_BGR2GRAY)
        xa, da = FEATURES[det](gray, descriptor=cfg.descriptor_opts)
        for f in FACTORS:
            small, T = downscaled_copy(gray, f)
            xb, db = FEATURES[det](small, descriptor=cfg.descriptor_opts)
            m, _ = match_descriptors(da, db, cfg.ratio_value)
            ok = correct_matches(xa, xb, m, T)
            rows.append(dict(detector=det, pair=f"down {f}x", kp_a=len(xa), kp_b=len(xb), matches=len(m),
                             correct=int(ok.sum()), precision=float(ok.mean()) if len(ok) else np.nan,
                             truth="test_pairs.py, 2 px"))
    write_table("E1a", rows, cfg, "Correct matches: adjacent pairs against the check-point homography "
                "(or RANSAC inliers if there are no check points), downscaled copies against the known transform. "
                "median_error, within_10px: transfer error of every match against the check-point H. "
                f"_above, _below: matches above and below row {RAILING_Y} of the first frame (the near railing is below); "
                f"far_miss: share of them with an error over {FAR_MISS:.0f} px.")
    # detection + description time per frame. Kept out of table.json: it depends on the machine.
    gray = cv2.cvtColor(images[len(images) // 2], cv2.COLOR_BGR2GRAY)
    timing = {}
    for det in ("harris", "sift"):
        runs = []
        for _ in range(3):
            t = time.perf_counter()
            FEATURES[det](gray, descriptor=cfg.descriptor_opts)
            runs.append(time.perf_counter() - t)
        timing[det] = float(np.median(runs))
    with open(os.path.join(out_dir("E1a"), "timing.json"), "w") as f:
        json.dump({"seconds_per_frame_median_of_3": timing, "frame_size": list(gray.shape),
                   "note": "machine-dependent; not part of the reproducibility check"}, f, indent=1)
    print("time per frame (s):", {k: round(v, 3) for k, v in timing.items()})
    groups = list(dict.fromkeys(r["pair"] for r in rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, key, lab, f in ((a1, "correct", "correct matches", "{:.0f}"), (a2, "precision", "precision", "{:.0%}")):
        vals = {d: [next((r[key] for r in rows if r["detector"] == d and r["pair"] == g), np.nan) for g in groups]
                for d in ("harris", "sift")}
        grouped_bars(ax, groups, ["harris", "sift"], vals, f)
        style(ax, f"E1a {lab}", None, lab)
    save_fig(fig, "E1a", "e1a_detectors.png")


# ----------------------------------------------------------------------------------- E1b

# Adding improvements one at a time: name -> keyword arguments of sift_features (cumulative).
E1B_VARIANTS = {
    "lecture baseline": {},
    "+ orientation peak interpolation": {"descriptor": {"interp_peak": True}},   # Lowe 2004, sec. 5
    "+ scale-proportional window": {"descriptor": {"interp_peak": True, "scale_window": True}},  # sec. 6.1
}
# Removing each improvement from the final version, one at a time.
E1B_FINAL = {"interp_peak": True, "scale_window": True}
E1B_ABLATION = {"final": dict(E1B_FINAL)}
# --descriptor choices for the pipeline (every experiment but E1b, and the final panorama)
DESCRIPTORS = {"lecture": {}, "interp": {"interp_peak": True}, "final": E1B_FINAL}
E1B_ABLATION.update({f"final - {k}": {**E1B_FINAL, k: False} for k in E1B_FINAL})


def exp_e1b(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    gray = cv2.cvtColor(images[len(images) // 2], cv2.COLOR_BGR2GRAY)
    copies = [(f"down {f}x", *downscaled_copy(gray, f)) for f in FACTORS] + \
             [(f"rot {a}", *rotated_copy(gray, a)) for a in ANGLES]
    studies = {"add": E1B_VARIANTS,
               "remove": {name: {"descriptor": opts} for name, opts in E1B_ABLATION.items()}}
    scores = {}                                  # the same options are scored once
    rows = []
    for study, variants in studies.items():
        for name, kw in variants.items():
            key = json.dumps(kw, sort_keys=True)
            if key not in scores:
                xa, da = sift_features(gray, **kw)
                scores[key] = []
                for pname, img, T in copies:
                    xb, db = sift_features(img, **kw)
                    m, _ = match_descriptors(da, db, cfg.ratio_value)
                    ok = correct_matches(xa, xb, m, T)
                    scores[key].append(dict(pair=pname, matches=len(m), correct=int(ok.sum()),
                                            precision=float(ok.mean()) if len(ok) else np.nan))
            rows += [dict(study=study, variant=name, **r) for r in scores[key]]
    write_table("E1b", rows, cfg, "SIFT variants on the test copies of the middle frame (test_pairs.py, 2 px). "
                "study add: improvements added one at a time (cumulative). study remove: each improvement "
                "taken out of the final version.")
    groups = [c[0] for c in copies]
    for study, fname in (("add", "e1b_variants.png"), ("remove", "e1b_ablation.png")):
        names = list(studies[study])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
        for ax, key, f in ((a1, "correct", "{:.0f}"), (a2, "precision", "{:.0%}")):
            vals = {n: [next(r[key] for r in rows if r["study"] == study and r["variant"] == n and r["pair"] == g)
                        for g in groups] for n in names}
            grouped_bars(ax, groups, names, vals, f)
            style(ax, f"E1b {key} ({'adding' if study == 'add' else 'removing'} improvements)", None, key)
        save_fig(fig, "E1b", fname)


# ----------------------------------------------------------------------------------- edge rejection

def exp_edge(cfg):
    """Follow-up of E1a: SIFT without and with Lowe's edge rejection (2004, sec. 4.1; r = 10 as in the
    paper), with the lecture's and the final descriptor."""
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    cps = load_checkpoints(cfg.set)
    if not cps:
        raise MissingData(f"checkpoints/{cfg.set}.json is needed")
    gray = cv2.cvtColor(images[len(images) // 2], cv2.COLOR_BGR2GRAY)
    copies = [(f"down {f}x", *downscaled_copy(gray, f)) for f in FACTORS] + \
             [(f"rot {a}", *rotated_copy(gray, a)) for a in ANGLES]
    rows = []
    for desc in ("lecture", "final"):
        for edge in (None, 10):
            kw = dict(descriptor=DESCRIPTORS[desc], edge_ratio=edge)
            head = dict(descriptor=desc, edge_ratio=edge or "off")
            feats = [sift_features(im, **kw) for im in images]
            for i in range(len(images) - 1):
                (xa, da), (xb, db) = feats[i], feats[i + 1]
                cp = cps[f"{i}-{i + 1}"]
                m, _ = match_descriptors(db, da, cfg.ratio_value)
                src, dst = xb[m[:, 0]], xa[m[:, 1]]
                err = transfer_error(dlt_homography(cp[:, 2:], cp[:, :2], normalize=True), src, dst)
                ok = err < cfg.truth_tol
                # effect on the alignment: refit H over many RANSAC seeds
                res = [ransac_homography(src, dst, **ransac_args(cfg, refit=True, seed=s)) for s in MANY_SEEDS]
                e = [reprojection_error(r.H, cp) for r in res]
                rows.append(dict(**head, pair=f"{i}-{i + 1}", kp_a=len(xa), kp_b=len(xb), matches=len(m),
                                 correct=int(ok.sum()), precision=float(ok.mean()), **railing_split(dst, err, ok),
                                 refit_inliers_mean=float(np.mean([r.n_inliers for r in res])),
                                 refit_error_mean=float(np.mean(e)), refit_error_std=float(np.std(e))))
            xa, da = sift_features(gray, **kw)
            for pname, img, T in copies:
                xb, db = sift_features(img, **kw)
                m, _ = match_descriptors(da, db, cfg.ratio_value)
                ok = correct_matches(xa, xb, m, T)
                rows.append(dict(**head, pair=pname, kp_a=len(xa), kp_b=len(xb), matches=len(m),
                                 correct=int(ok.sum()), precision=float(ok.mean()) if len(ok) else np.nan))
    write_table("edge", rows, cfg, "SIFT without (off) and with edge rejection (Lowe 2004, sec. 4.1). Adjacent pairs "
                f"against the check-point H ({cfg.truth_tol} px), split at row {RAILING_Y} as in E1a; copies against the "
                f"known transform (2 px). refit_*: refit H over {len(MANY_SEEDS)} RANSAC seeds, error on the check points.")


# ----------------------------------------------------------------------------------- E2

def exp_e2(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    rows = []
    for ratio in (None, 0.6, 0.75, 0.9):
        pair, res, _ = run_pipeline(images, cfg, cfg.set, ratio=ratio)
        for i, r in enumerate(res):
            rows.append(dict(ratio="off" if ratio is None else ratio, pair=f"{i}-{i + 1}", matches=len(r.src),
                             inliers=r.n_inliers, inlier_ratio=r.inlier_ratio,
                             iterations_needed=float(iterations_needed(r.inlier_ratio))))
    write_table("E2", rows, cfg, "Iterations needed: N = log(1 - 0.99) / log(1 - w^4) with w the inlier ratio found.")
    pairs = list(dict.fromkeys(r["pair"] for r in rows))
    ratios = list(dict.fromkeys(r["ratio"] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, key, lab in zip(axes, ("matches", "inlier_ratio", "iterations_needed"),
                            ("matches", "inlier ratio", "RANSAC iterations needed")):
        for k, p in enumerate(pairs):
            ax.plot(range(len(ratios)), [next(r[key] for r in rows if r["pair"] == p and r["ratio"] == q) for q in ratios],
                    "o-", color=COLORS[k], linewidth=2, label=f"pair {p}")
        ax.set_xticks(range(len(ratios)))
        ax.set_xticklabels([str(q) for q in ratios])
        if key == "iterations_needed":
            ax.set_yscale("log")
        style(ax, lab, "ratio test", None)
    axes[0].legend(frameon=False, fontsize=8)
    save_fig(fig, "E2", "e2_ratio.png")


# ----------------------------------------------------------------------------------- E3

def exp_e3(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    cps = load_checkpoints(cfg.set)
    if not cps:
        raise MissingData(f"checkpoints/{cfg.set}.json is missing (five hand-marked points per adjacent pair)")
    rows = []
    for refit in (False, True):
        for norm in (False, True):
            errs = {}
            for seed in MANY_SEEDS:
                pair, res, _ = run_pipeline(images, cfg, cfg.set, refit=refit, normalize=norm, seed=seed)
                for i, H in enumerate(pair):
                    key = f"{i}-{i + 1}"
                    if key in cps:
                        errs.setdefault(key, []).append(reprojection_error(H, cps[key]))
            for key, e in errs.items():
                rows.append(dict(model="refit" if refit else "4-point", normalize=norm, pair=key,
                                 error_mean=float(np.mean(e)), error_std=float(np.std(e)), runs=len(e)))
    write_table("E3", rows, cfg, f"Reprojection error (px) on the check points, mean and std over {len(MANY_SEEDS)} RANSAC seeds.")
    groups = list(dict.fromkeys(r["pair"] for r in rows))
    names = [f"{m}{' + norm' if n else ''}" for m in ("4-point", "refit") for n in (False, True)]
    vals = {nm: [next(r["error_mean"] for r in rows if f"{r['model']}{' + norm' if r['normalize'] else ''}" == nm
                      and r["pair"] == g) for g in groups] for nm in names}
    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    grouped_bars(ax, groups, names, vals, "{:.2f}")
    style(ax, "E3 reprojection error on hand-marked check points", "pair", "px")
    save_fig(fig, "E3", "e3_homography.png")


# ----------------------------------------------------------------------------------- E4

def exp_e4(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    cps = load_checkpoints(cfg.set)
    feats = features(images, cfg.detector, cfg.set, cfg.descriptor_opts)
    rows = []
    for i in range(len(images) - 1):
        (xa, da), (xb, db) = feats[i], feats[i + 1]
        m, _ = match_descriptors(db, da, cfg.ratio_value)
        src, dst = xb[m[:, 0]], xa[m[:, 1]]
        key = f"{i}-{i + 1}"
        for iters in (20, 100, 500):
            for tau in (1.0, 3.0, 10.0):
                inl, inl3, err = [], [], []
                for seed in SEEDS:
                    r = ransac_homography(src, dst, **ransac_args(cfg, n_iters=iters, tau=tau, seed=seed))
                    inl.append(r.n_inliers)
                    inl3.append(int((transfer_error(r.H, src, dst) < 3.0).sum()))
                    if cps and key in cps:
                        err.append(reprojection_error(r.H, cps[key]))
                rows.append(dict(pair=key, iterations=iters, tau=tau, matches=len(m),
                                 inliers_mean=float(np.mean(inl)), inliers_var=float(np.var(inl)),
                                 inliers_at_3px_mean=float(np.mean(inl3)),
                                 reproj_mean=float(np.mean(err)) if err else np.nan,
                                 reproj_var=float(np.var(err)) if err else np.nan))
    write_table("E4", rows, cfg, f"{len(SEEDS)} runs per cell (seeds {SEEDS[0]}-{SEEDS[-1]}). inliers counts at the "
                "cell's own tau; inliers_at_3px counts every H at 3 px so cells compare; reproj on the check points.")
    pairs = list(dict.fromkeys(r["pair"] for r in rows))
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 3.8), constrained_layout=True, squeeze=False)
    for ax, p in zip(axes[0], pairs):
        for k, tau in enumerate((1.0, 3.0, 10.0)):
            sel = [r for r in rows if r["pair"] == p and r["tau"] == tau]
            ax.errorbar([r["iterations"] for r in sel], [r["inliers_mean"] for r in sel],
                        yerr=[np.sqrt(r["inliers_var"]) for r in sel], fmt="o-", color=COLORS[k],
                        linewidth=2, capsize=3, label=f"τ = {tau:g} px")
        ax.set_xscale("log")
        ax.set_xticks([20, 100, 500])
        ax.set_xticklabels(["20", "100", "500"])
        style(ax, f"E4 pair {p}: inliers (mean ± std, 10 runs)", "iterations", "inliers")
        ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "E4", "e4_ransac.png")
    # what too few iterations do to the panorama: the run's own seed, both on the canvas of 500 iterations,
    # with a 50 px band so that only the alignment differs
    Hs = {n: run_pipeline(images, cfg, cfg.set, n_iters=n)[2] for n in (500, 20)}
    offset, shape = canvas_for(Hs[500], [im.shape for im in images])
    for n, H in Hs.items():
        warped = [inverse_warp(im.astype(np.float64), offset @ h, shape) for im, h in zip(images, H)]
        save_image("E4", f"pano_iters_{n}.jpg", blend_sequence(warped, 50.0)[0])


def exp_tau(cfg):
    """Follow-up of E4: is the small effect of tau only due to the many matches? All matches and a random
    quarter of them (drawn again for every seed), with and without the refit."""
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    cps = load_checkpoints(cfg.set)
    if not cps:
        raise MissingData(f"checkpoints/{cfg.set}.json is needed")
    feats = features(images, cfg.detector, cfg.set, cfg.descriptor_opts)
    rows = []
    for i in range(len(images) - 1):
        (xa, da), (xb, db) = feats[i], feats[i + 1]
        m, _ = match_descriptors(db, da, cfg.ratio_value)
        cp = cps[f"{i}-{i + 1}"]
        for share in (1.0, 0.25):
            n = int(len(m) * share)
            for refit in (False, True):
                for tau in (1.0, 3.0, 10.0):
                    inl, err = [], []
                    for seed in MANY_SEEDS:
                        q = m[np.random.default_rng(1000 + seed).permutation(len(m))[:n]]
                        res = ransac_homography(xb[q[:, 0]], xa[q[:, 1]],
                                                **ransac_args(cfg, tau=tau, seed=seed, refit=refit))
                        inl.append(res.n_inliers)
                        err.append(reprojection_error(res.H, cp))
                    err = np.array(err)
                    rows.append(dict(pair=f"{i}-{i + 1}", matches=n, refit=refit, tau=tau, inliers_mean=float(np.mean(inl)),
                                     error_mean=float(err.mean()), error_std=float(err.std()),
                                     error_median=float(np.median(err)), failed_over_10px=float(np.mean(err > 10))))
    write_table("tau", rows, cfg, f"{cfg.iters} RANSAC iterations, {len(MANY_SEEDS)} seeds per row; error on the check "
                "points (px); failed_over_10px: share of the seeds with an error over 10 px.")


# ----------------------------------------------------------------------------------- E5

def exp_e5(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    _, _, Hs = run_pipeline(images, cfg, cfg.set)
    offset, shape = canvas_for(Hs, [im.shape for im in images])
    rows, worst = [], None
    for k, (im, H) in enumerate(zip(images, Hs)):
        G = offset @ H
        _, foot = inverse_warp(im[..., 0].astype(np.float64), G, shape, interp="nearest")
        for method in ("forward", "inverse"):
            for interp in ("nearest", "bilinear"):
                warp = forward_warp if method == "forward" else inverse_warp
                img_w, m = warp(im.astype(np.float64), G, shape, interp=interp)
                h = holes(m, foot)
                rows.append(dict(frame=k, method=method, interp=interp, footprint_px=int(foot.sum()),
                                 holes=int(h.sum()), hole_fraction=float(h.sum() / max(foot.sum(), 1))))
                if method == "forward" and interp == "nearest" and (worst is None or h.sum() > worst[0]):
                    worst = (int(h.sum()), k)
    write_table("E5", rows, cfg, "Holes: canvas pixels inside the warped frame (inverse-warping footprint) that "
                "received no value. Canvas of the chained panorama.")
    # figure: the frame with most forward-warping holes, as the methods leave it (holes stay black). The
    # window lies inside the warped frame, where forward bilinear (splatting) leaves the most holes; its pixels are
    # enlarged without smoothing, so that single holes stay visible.
    k, size = worst[1], 120
    G, src = offset @ Hs[k], images[k].astype(np.float64)
    _, foot = inverse_warp(src, G, shape, interp="nearest")
    bil, m = forward_warp(src, G, shape, interp="bilinear")
    inv, _ = inverse_warp(src, G, shape, interp="bilinear")
    dens = box_sum(holes(m, foot).astype(np.float64), size + 1)
    dens[box_sum((~foot).astype(np.float64), size + 1) > 0] = -1
    dens[:size // 2] = dens[-size // 2:] = dens[:, :size // 2] = dens[:, -size // 2:] = -1
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    win = (slice(cy - size // 2, cy + size // 2), slice(cx - size // 2, cx + size // 2))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3), constrained_layout=True)
    for ax, c, t in zip(axes, (bil, inv), ("forward, bilinear (splatting)", "inverse, bilinear")):
        ax.imshow(cv2.cvtColor(to_uint8(c[win]), cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax.set_title(t, color=INK, fontsize=16, loc="left")
        ax.axis("off")
    save_fig(fig, "E5", "e5_holes.png")


# ----------------------------------------------------------------------------------- E6

def blend_measures(I1, m1, I2, m2, band):
    """Our two measures for one blending step (gray levels 0-255):

    seam_step  mean intensity jump that blending adds between neighbouring pixels: |delta a| times
               |I1 - I2| wherever a changes inside the overlap. A hard seam puts the whole
               difference into one pixel step; a wide band spreads it out.
    ghosting   mean over the overlap of 2 min(a, 1 - a) |I1 - I2|: how much of a differing second
               image is mixed in. 0 for a hard seam, |I1 - I2| for a plain average.
    """
    alpha = alpha_map(m1, m2, band)
    ov = m1 & m2
    union = m1 | m2
    d = np.abs(I1 - I2).mean(axis=2) if I1.ndim == 3 else np.abs(I1 - I2)
    jumps = []
    for ax in (0, 1):
        a0 = alpha.take(range(alpha.shape[ax] - 1), axis=ax)
        a1 = alpha.take(range(1, alpha.shape[ax]), axis=ax)
        o0, o1 = ov.take(range(ov.shape[ax] - 1), axis=ax), ov.take(range(1, ov.shape[ax]), axis=ax)
        u0, u1 = union.take(range(union.shape[ax] - 1), axis=ax), union.take(range(1, union.shape[ax]), axis=ax)
        d0, d1 = d.take(range(d.shape[ax] - 1), axis=ax), d.take(range(1, d.shape[ax]), axis=ax)
        da = np.abs(a1 - a0)
        valid = u0 & u1 & (o0 | o1) & (da > 0)
        jumps.append((da * np.where(o1, d1, d0))[valid])
    j = np.concatenate(jumps)
    w = 2 * np.minimum(alpha, 1 - alpha)
    return dict(overlap_px=int(ov.sum()), diff_mean=float(d[ov].mean()) if ov.any() else np.nan,
                seam_step=float(j.mean()) if len(j) else 0.0,
                seam_step_p99=float(np.percentile(j, 99)) if len(j) else 0.0,
                ghosting=float((w * d)[ov].mean()) if ov.any() else np.nan)


def exp_e6(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    _, _, Hs = run_pipeline(images, cfg, cfg.set)
    warped, _, shape = warp_all(images, Hs)
    # crop at the 240 x 480 window of the overlaps where adjacent frames differ most
    score = np.zeros(shape)
    for (a, ma), (b, mb) in zip(warped[:-1], warped[1:]):
        score += np.where(ma & mb, np.abs(a - b).mean(axis=2), 0)
    dens = box_sum(score, 121)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    y0, x0 = max(cy - 120, 0), max(cx - 240, 0)
    rows, tiles = [], []
    for band in E6_BANDS:
        pano, _, steps = blend_sequence(warped, band)
        for s, (I1, m1, I2, m2) in enumerate(steps):
            rows.append(dict(band=str(band), step=("0" if s == 0 else f"0..{s}") + f" + {s + 1}", **blend_measures(I1, m1, I2, m2, band)))
        save_image("E6", f"pano_band_{band}.jpg", pano)
        tile = to_uint8(pano[y0:y0 + 240, x0:x0 + 480]).copy()
        cv2.putText(tile, f"band = {band}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 255), 2)
        tiles.append(tile)
    write_table("E6", rows, cfg, "seam_step: mean |delta alpha| * |I1 - I2| where alpha changes in the overlap "
                "(gray levels); ghosting: mean 2 min(alpha, 1 - alpha) |I1 - I2| over the overlap. Our measures.")
    cv2.imwrite(os.path.join(out_dir("E6"), "e6_crops.jpg"), np.vstack(tiles))
    print(f"-> results/E6/e6_crops.jpg (window x {x0}-{x0 + 480}, y {y0}-{y0 + 240})")
    bands = [str(b) for b in E6_BANDS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for ax, key, lab in ((axes[0], "seam_step", "seam step (gray levels)"), (axes[1], "ghosting", "ghosting (gray levels)")):
        steps = list(dict.fromkeys(r["step"] for r in rows))
        vals = {st: [next(r[key] for r in rows if r["band"] == b and r["step"] == st) for b in bands] for st in steps}
        grouped_bars(ax, bands, steps, vals, "{:.1f}")
        style(ax, f"E6 {lab}", "band width", None)
    save_fig(fig, "E6", "e6_blending.png")


# ----------------------------------------------------------------------------------- E7

def exp_e7(cfg):
    cps = load_checkpoints("set1_e7")
    rows = []
    for n in E7_EVERY:
        folder = os.path.join(ROOT, "frames", f"set1_e7_every{n}")
        if not frame_files(folder):
            raise MissingData(f"frames/set1_e7_every{n} is missing; make it with\n"
                              f"  python extract_frames.py videos/set1_e7.mp4 --every {n} -o frames/set1_e7_every{n}")
        images = load_frames(folder)
        inl, errs = [], []
        for seed in MANY_SEEDS:
            pair, res, _ = run_pipeline(images, cfg, f"e7_{n}", seed=seed)
            inl += [r.n_inliers for r in res]
            if cps and "first-last" in cps:
                errs.append(reprojection_error(chain_to_reference(pair, "first")[-1], cps["first-last"]))
        rows.append(dict(every=n, frames=len(images), pairs=len(images) - 1, inliers_min=int(min(inl)),
                         inliers_mean=float(np.mean(inl)), inliers_max=int(max(inl)),
                         accumulated_error_mean=float(np.mean(errs)) if errs else np.nan,
                         accumulated_error_std=float(np.std(errs)) if errs else np.nan,
                         accumulated_error_min=float(np.min(errs)) if errs else np.nan,
                         accumulated_error_max=float(np.max(errs)) if errs else np.nan, runs=len(MANY_SEEDS)))
    write_table("E7", rows, cfg, "accumulated error: reprojection error of the chained homography from the first "
                "to the last frame, on checkpoints/set1_e7.json 'first-last'. Inliers per pair and accumulated "
                f"error over {len(MANY_SEEDS)} RANSAC seeds.")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    xs = [r["every"] for r in rows]
    a1.plot(xs, [r["inliers_mean"] for r in rows], "o-", color=COLORS[0], linewidth=2, label="mean")
    a1.plot(xs, [r["inliers_min"] for r in rows], "o--", color=COLORS[1], linewidth=2, label="min")
    a1.legend(frameon=False, fontsize=8)
    style(a1, "E7 inliers per pair", "frame interval", "inliers")
    a2.errorbar(xs, [r["accumulated_error_mean"] for r in rows], yerr=[r["accumulated_error_std"] for r in rows],
                 fmt="o-", color=COLORS[0], linewidth=2, capsize=4)
    style(a2, f"E7 accumulated error at the last frame (mean ± std, {len(MANY_SEEDS)} seeds)", "frame interval", "px")
    save_fig(fig, "E7", "e7_interval.png")


# ----------------------------------------------------------------------------------- E8

def exp_e8(cfg):
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    rows = []
    for ref in ("first", "middle"):
        _, _, Hs = run_pipeline(images, cfg, cfg.set, reference=ref)
        _, (h, w) = canvas_for(Hs, [im.shape for im in images])
        st = [stretch(H, im.shape) for H, im in zip(Hs, images)]
        rows.append(dict(reference=ref, ref_index=reference_index(len(images), ref), canvas_w=w, canvas_h=h,
                         canvas_mpx=w * h / 1e6, stretch_first=st[0], stretch_last=st[-1], stretch_max=max(st)))
        warped, _, _ = warp_all(images, Hs)
        # a 50 px band whatever --band says: E8 compares the stretch, and ghosting would distract from it
        pano, _, _ = blend_sequence(warped, 50.0)
        save_image("E8", f"pano_ref_{ref}.jpg", pano)
    write_table("E8", rows, cfg, "stretch: area of the warped frame / its own area.")
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    grouped_bars(ax, ["first frame", "last frame"], ["first", "middle"],
                 {r["reference"]: [r["stretch_first"], r["stretch_last"]] for r in rows}, "{:.2f}")
    ax.set_yscale("log")
    style(ax, "E8 area stretch of the end frames, by reference frame", None, "stretch (log)")
    save_fig(fig, "E8", "e8_reference.png")


# ----------------------------------------------------------------------------------- E9

def exp_e9(cfg):
    images = load_frames(os.path.join(ROOT, "frames", "set2"))
    cps = load_checkpoints("set2")
    pair, res, Hs = run_pipeline(images, cfg, "set2")
    rows = []
    for i, (H, r) in enumerate(zip(pair, res)):
        e = transfer_error(H, r.src, r.dst)
        key = f"{i}-{i + 1}"
        rows.append(dict(pair=key, matches=len(r.src), inliers=r.n_inliers, inlier_ratio=r.inlier_ratio,
                         iterations_needed=float(iterations_needed(r.inlier_ratio)),
                         inlier_error_mean=float(e[r.inliers].mean()),
                         reproj_error=reprojection_error(H, cps[key]) if cps and key in cps else np.nan))
        if cps and key in cps:
            rows[-1].update(reproj_error_far=reprojection_error(H, np.delete(cps[key], SET2_NEAR, axis=0)),
                            reproj_error_railing=reprojection_error(H, cps[key][SET2_NEAR]))
    write_table("E9", rows, cfg, "Set 2 (walking past a near object) through the same pipeline. reproj_error: all check "
                "points; _far: the buildings; _railing: the near railing (checkpoints/set2.json, last two points).")
    warped, _, _ = warp_all(images, Hs)
    pano, _, _ = blend_sequence(warped, cfg.band_value)
    save_image("E9", "pano_set2.jpg", pano)
    # where it breaks: every match of pair 0-1 on frame 0, coloured by its transfer error under H
    r = res[0]
    e = transfer_error(pair[0], r.src, r.dst)
    fig, ax = plt.subplots(figsize=(9, 5.4), constrained_layout=True)
    ax.imshow(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
    sc = ax.scatter(r.dst[:, 0], r.dst[:, 1], c=np.clip(e, 0, 30), cmap="viridis", s=18,
                    edgecolors="white", linewidths=0.5)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="transfer error under H (px, clipped at 30)")
    ax.set_title("E9 Set 2, pair 0-1: matches on frame 0 coloured by their error under the RANSAC H",
                 color=INK, fontsize=10, loc="left")
    ax.axis("off")
    save_fig(fig, "E9", "e9_residuals.png")


# ----------------------------------------------------------------------------------- supplementary

def exp_descriptor(cfg):
    """Which descriptor for the final panorama: lecture / interp / final on the adjacent pairs, with refit,
    over MANY_SEEDS. Pair 1-2 is scored on the check points (the scene beyond the railing) and on
    checkpoints/set1_foreground.json (the near railing): one H cannot fit both (parallax)."""
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    cps = load_checkpoints(cfg.set)
    fg = load_checkpoints(f"{cfg.set}_foreground") or {}
    if not cps:
        raise MissingData(f"checkpoints/{cfg.set}.json is missing")
    rows = []
    for name, opts in DESCRIPTORS.items():
        c = argparse.Namespace(**{**vars(cfg), "descriptor": name, "descriptor_opts": dict(opts)})
        per = {}
        for seed in MANY_SEEDS:
            pair, res, _ = run_pipeline(images, c, cfg.set, refit=True, seed=seed)
            for i, H in enumerate(pair):
                key = f"{i}-{i + 1}"
                d = per.setdefault(key, dict(far=[], near=[], inliers=[], near_share=[]))
                d["far"].append(reprojection_error(H, cps[key]))
                if key in fg:
                    d["near"].append(reprojection_error(H, fg[key]))
                r = res[i]
                d["inliers"].append(r.n_inliers)
                d["near_share"].append(float(np.mean(r.dst[r.inliers][:, 1] > images[i].shape[0] * 5 / 9)))
        for key, d in per.items():
            row = dict(descriptor=name, pair=key, inliers_mean=float(np.mean(d["inliers"])),
                       inliers_lower_share=float(np.mean(d["near_share"])),
                       error_checkpoints_mean=float(np.mean(d["far"])), error_checkpoints_std=float(np.std(d["far"])))
            if d["near"]:
                n_far, n_near = len(cps[key]), len(fg[key])
                row.update(error_foreground_mean=float(np.mean(d["near"])), error_foreground_std=float(np.std(d["near"])),
                           error_all_mean=float(np.mean((np.array(d["far"]) * n_far + np.array(d["near"]) * n_near)
                                                        / (n_far + n_near))))
            rows.append(row)
    write_table("descriptor", rows, cfg, f"SIFT, refit, {len(MANY_SEEDS)} RANSAC seeds. error_checkpoints: "
                f"checkpoints/{cfg.set}.json; error_foreground: checkpoints/{cfg.set}_foreground.json (near railing); "
                "error_all: both, weighted by point count. inliers_lower_share: inliers below 5/9 of the height.")


def exp_orientation(cfg):
    """How often the lecture's 10-degree orientation bins split a true correspondence between adjacent
    frames, and how far apart the interpolated orientations are. True pairs: key-points of frame i+1
    mapped by the refit H of the pipeline to within 1.5 px of a key-point of frame i on the same
    octave and layer (found by position only, not by the descriptor)."""
    from pano.sift_detector import detect_sift
    from pano.sift_descriptor import describe_sift_keypoints
    from pano.homography import apply_homography
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    c = argparse.Namespace(**{**vars(cfg), "descriptor": "lecture", "descriptor_opts": {}})
    pair, _, _ = run_pipeline(images, c, cfg.set, refit=True)
    keys = []
    for im in images:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        xy, info, pyr = detect_sift(g, return_pyramid=True)
        _, t0 = describe_sift_keypoints(info, pyr)
        _, t1 = describe_sift_keypoints(info, pyr, interp_peak=True)
        keys.append((xy, info["octave"].astype(int), info["layer"].astype(int), np.degrees(t0), np.degrees(t1)))
    wrap = lambda d: (d + 180) % 360 - 180                                   # noqa: E731
    rows = []
    for i, H in enumerate(pair):
        (xa, oa, la, a0, a1), (xb, ob, lb, b0, b1) = keys[i], keys[i + 1]
        pb = apply_homography(H, xb)
        dist = np.linalg.norm(pb[:, None] - xa[None], axis=2)
        j = dist.argmin(axis=1)
        ok = (dist[np.arange(len(xb)), j] < 1.5) & (ob == oa[j]) & (lb == la[j])
        b, a = np.where(ok)[0], j[ok]
        step = np.stack([np.cos(np.radians(b0[b])), np.sin(np.radians(b0[b]))], 1) * 3
        q0, q1 = apply_homography(H, xb[b]), apply_homography(H, xb[b] + step)
        rot = wrap(np.degrees(np.arctan2(q1[:, 1] - q0[:, 1], q1[:, 0] - q0[:, 0])) - b0[b])
        d0, d1 = np.abs(wrap(a0[a] - b0[b])), np.abs(wrap(a1[a] - b1[b]))
        rows.append(dict(pair=f"{i}-{i + 1}", true_pairs=len(b), rotation_by_H_median_deg=float(np.median(rot)),
                         lecture_same_bin=float(np.mean(d0 < 1)), lecture_one_bin_apart=float(np.mean(np.abs(d0 - 10) < 1)),
                         lecture_further=float(np.mean(d0 > 11)),
                         interp_median_deg=float(np.median(d1)), interp_within_5deg=float(np.mean(d1 < 5)),
                         interp_further_11deg=float(np.mean(d1 > 11))))
    write_table("orientation", rows, cfg, "True correspondences between adjacent frames (refit H, 1.5 px, same "
                "octave and layer). lecture_*: share whose 10-degree bins agree / differ by one bin / differ more. "
                "interp_*: absolute difference of the interpolated orientations.")


# ----------------------------------------------------------------------------------- final

def exp_final(cfg):
    """Final panorama with the settings given on the command line, in results/final/<set>_<detector>_<descriptor>/."""
    images = load_frames(os.path.join(ROOT, "frames", cfg.set))
    pair, res, Hs = run_pipeline(images, cfg, cfg.set)
    warped, offset, _ = warp_all(images, Hs)
    pano, _, _ = blend_sequence(warped, cfg.band_value)
    name = f"final/{cfg.set}_{cfg.detector}_{cfg.descriptor}"
    save_image(name, "panorama.jpg", pano)
    rows = [dict(frame=k, inliers_to_next=res[k].n_inliers if k < len(res) else "", stretch=stretch(H, im.shape),
                 H_to_canvas=json.dumps(np.round(offset @ H, 6).tolist())) for k, (H, im) in enumerate(zip(Hs, images))]
    cps = load_checkpoints(cfg.set) or {}
    for i, H in enumerate(pair):
        cp = cps.get(f"{i}-{i + 1}")
        rows[i]["reproj_to_next"] = reprojection_error(H, cp) if cp is not None else ""
    write_table(name, rows, cfg, f"Final panorama of {cfg.set} with {cfg.detector}. reproj_to_next: "
                "reprojection error (px) of the pair H on the check points.")


EXPERIMENTS = {"E1a": exp_e1a, "E1b": exp_e1b, "E2": exp_e2, "E3": exp_e3, "E4": exp_e4, "E5": exp_e5,
               "E6": exp_e6, "E7": exp_e7, "E8": exp_e8, "E9": exp_e9,
               "descriptor": exp_descriptor, "orientation": exp_orientation, "edge": exp_edge, "tau": exp_tau,
               "final": exp_final}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the comparison experiments (results go to results/<exp>/).")
    p.add_argument("--exp", required=True, choices=list(EXPERIMENTS) + ["all"])
    p.add_argument("--set", default="set1", help="frame set under frames/ (default set1)")
    p.add_argument("--detector", default="sift", choices=list(FEATURES))
    p.add_argument("--descriptor", default="lecture", choices=list(DESCRIPTORS),
                   help="lecture: the lecture's descriptor; interp: orientation peak interpolation only; "
                        "final: with all E1b improvements")
    p.add_argument("--ratio", default="0.75", help="ratio test threshold, or 'off'")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--refit", action="store_true", help="refit H on all inliers (off: the lecture's 4-point model)")
    p.add_argument("--normalize", action="store_true", help="Hartley coordinate normalization in DLT")
    p.add_argument("--reference", default="middle", help="first | middle | frame index")
    p.add_argument("--band", default="lecture", help="lecture | overlap | width in px")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results", default="results", help="output folder (default results/)")
    p.add_argument("--truth-tol", type=float, default=3.0, help="E1a: px tolerance against the check-point H")
    a = p.parse_args(argv)
    a.descriptor_opts = dict(DESCRIPTORS[a.descriptor])
    a.ratio_value = None if a.ratio == "off" else float(a.ratio)
    a.band_value = a.band if a.band in ("lecture", "overlap") else float(a.band)
    if a.reference not in ("first", "middle"):
        a.reference = int(a.reference)
    return a


def main(argv=None):
    global RESULTS
    cfg = parse_args(argv)
    RESULTS = os.path.join(ROOT, cfg.results)
    names = [n for n in EXPERIMENTS if n != "final"] if cfg.exp == "all" else [cfg.exp]
    for name in names:
        print(f"\n=== {name} ===")
        t = time.time()
        try:
            EXPERIMENTS[name](cfg)
        except MissingData as e:
            print(f"skipped: {e}")
            continue
        print(f"({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
