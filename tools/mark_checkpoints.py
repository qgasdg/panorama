#!/usr/bin/env python3
"""mark_checkpoints.py — mark check points by hand (spec 2.3) and save them as JSON.

    python tools/mark_checkpoints.py --set set1        # pairs 0-1, 1-2 -> checkpoints/set1.json
    python tools/mark_checkpoints.py --set set2        # pair 0-1       -> checkpoints/set2.json
    python tools/mark_checkpoints.py --frames frames/set1_e7_every5 --first-last --out checkpoints/set1_e7.json
    python tools/mark_checkpoints.py --set set1 --pairs 1-2 --out checkpoints/set1_foreground.json

A help page opens first; click or press any key to start. Two windows open.
  "frames": the two frames of the pair side by side (shrunk to fit the screen).
  "zoom":   a 10x view of the 41 x 41 pixels under the mouse in "frames", one square per pixel.

How to mark one point pair
  1. Move the mouse over a sharp spot in the LEFT frame (a window corner, the end of a sign).
  2. Click it in "frames". For pixel accuracy, press SPACE to freeze "zoom" where the mouse is,
     move into "zoom" and click the exact pixel there (the freeze ends after that click).
  3. Do the same for the same physical spot in the RIGHT frame.
  Five point pairs per frame pair; spread them over the region where the frames overlap, and avoid
  things that moved between the frames.

Keys (with the "frames" or "zoom" window in front)
  u  undo the last click          r  clear this pair
  n  next pair (needs 5 points)   p  previous pair
  s  save now                     q or ESC  save and quit
  SPACE  freeze / unfreeze "zoom" h  show the help page
The letter keys also work while the Korean input source is on.

The file is saved after every completed point pair. Points already in the file are loaded, so you
can stop and continue later. Coordinates are in the pixels of the frame files (pixel centres at
integers), as the spec asks: {"0-1": [[x, y, x', y'], ...]}, (x, y) in the first frame.
"""
import argparse
import ctypes
import ctypes.util
import glob
import json
import os
import sys

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_POINTS = 5
GAP = 12                 # pixels between the two frames in the "frames" window
ZOOM_HALF = 20           # zoom shows (2 * 20 + 1)^2 frame pixels
ZOOM_SCALE = 10          # screen pixels per frame pixel in "zoom"
BAR = 34                 # status bar height
# the characters the same keys give with the Korean (2-set) layout, with and without shift
KOREAN_KEYS = {"\u3142": "q", "\u3143": "q", "\u3155": "u", "\u3131": "r", "\u3132": "r", "\u315c": "n",
               "\u3154": "p", "\u3156": "p", "\u3134": "s", "\u3157": "h"}
HELP = [
    ("HOW TO MARK CHECK POINTS", 1.0, True),
    (f"Mark {N_POINTS} pairs of points. Each pair is the same physical spot in both frames.", 0.6, False),
    ("", 0.6, False),
    ("1.  Move the mouse over a sharp spot in the LEFT frame, such as a window corner.", 0.6, False),
    ("2.  Press SPACE to freeze the zoom window.", 0.6, False),
    ("3.  Click the exact pixel in the zoom window.", 0.6, False),
    ("4.  Do the same for the same spot in the RIGHT frame. The pair is then saved.", 0.6, False),
    (f"5.  After {N_POINTS} pairs, press n for the next frames, or q to finish.", 0.6, False),
    ("", 0.6, False),
    ("Spread the points over the overlap. Avoid things that moved between the frames.", 0.6, False),
    ("", 0.6, False),
    ("SPACE  freeze zoom      u  undo      r  clear this pair      s  save", 0.6, True),
    ("n  next pair      p  previous pair      h  this page      q or ESC  save and quit", 0.6, True),
    ("", 0.6, False),
    ("Click or press any key to start", 0.75, True),
]
LEFT_COLOR, RIGHT_COLOR, PENDING = (230, 120, 40), (40, 160, 240), (60, 60, 240)


# ------------------------------------------------------------------- pure functions (tested)

def fit_scale(shape_a, shape_b, max_width):
    """Scale that fits both frames side by side into max_width screen pixels (never enlarges)."""
    total = shape_a[1] + shape_b[1]
    return min(1.0, (max_width - GAP) / total)


def screen_to_frame(u, v, scale, width_a):
    """A click (u, v) in the "frames" window -> (side, x, y) in frame pixels, or None on the gap.
    side 0 is the left frame, 1 the right. Screen pixel u covers frame x in [u / s, (u + 1) / s),
    whose centre is (u + 0.5) / s - 0.5 in a frame with pixel centres at integers."""
    v = v - BAR
    if v < 0:
        return None
    left_w = int(round(width_a * scale))
    if u < left_w:
        side, uu = 0, u
    elif u >= left_w + GAP:
        side, uu = 1, u - left_w - GAP
    else:
        return None
    return side, (uu + 0.5) / scale - 0.5, (v + 0.5) / scale - 0.5


def zoom_to_frame(u, v, center):
    """A click (u, v) in the "zoom" window -> (x, y) in frame pixels: the centre of the pixel hit."""
    cx, cy = center
    return int(round(cx)) - ZOOM_HALF + u // ZOOM_SCALE, int(round(cy)) - ZOOM_HALF + v // ZOOM_SCALE


def decode_key(code):
    """cv2.waitKeyEx code -> the key as a lower-case Latin character, "esc", or None if no key was pressed.
    With the Korean input source on, the q key arrives as a Korean letter; waitKey would cut it to 8 bits."""
    if code < 0:
        return None
    if code == 27:
        return "esc"
    ch = chr(code & 0xFFFF)
    return KOREAN_KEYS.get(ch, ch.lower())


def pair_keys(n_frames, first_last):
    return ["first-last"] if first_last else [f"{i}-{i + 1}" for i in range(n_frames - 1)]


def pair_frames(key, n_frames):
    if key == "first-last":
        return 0, n_frames - 1
    a, b = key.split("-")
    return int(a), int(b)


def load_points(path):
    if os.path.exists(path):
        with open(path) as f:
            return {k: [list(map(float, p)) for p in v] for k, v in json.load(f).items()}
    return {}


def save_points(path, points):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    clean = {k: [[round(c, 2) for c in p] for p in v] for k, v in points.items() if v}
    with open(path, "w") as f:
        json.dump(clean, f, indent=1)


# ------------------------------------------------------------------- the marking session

class Marker:
    def __init__(self, frames, keys, out, max_width):
        self.frames, self.keys, self.out = frames, keys, out
        self.points = load_points(out)
        self.k = next((i for i, key in enumerate(keys) if len(self.points.get(key, [])) < N_POINTS), 0)
        self.pending = None                 # (x, y) clicked in the left frame, waiting for the right
        self.hover = (0, frames[0].shape[1] / 2, frames[0].shape[0] / 2)
        self.max_width = max_width
        self.message = ""

    # current pair
    @property
    def key(self):
        return self.keys[self.k]

    def images(self):
        a, b = pair_frames(self.key, len(self.frames))
        return self.frames[a], self.frames[b]

    def pts(self):
        return self.points.setdefault(self.key, [])

    # actions
    def click(self, side, x, y):
        A, B = self.images()
        img = A if side == 0 else B
        if not (0 <= x <= img.shape[1] - 1 and 0 <= y <= img.shape[0] - 1):
            return
        if len(self.pts()) >= N_POINTS and self.pending is None:
            self.message = f"{N_POINTS} points done: press n for the next pair, or u to undo"
        elif side == 0:
            self.pending = (x, y)
            self.message = "now click the same spot in the RIGHT frame"
        elif self.pending is None:
            self.message = "click the LEFT frame first"
        else:
            self.pts().append([self.pending[0], self.pending[1], x, y])
            self.pending = None
            save_points(self.out, self.points)
            self.message = f"saved point {len(self.pts())} of pair {self.key}"

    def undo(self):
        if self.pending is not None:
            self.pending = None
        elif self.pts():
            self.pts().pop()
            save_points(self.out, self.points)
        self.message = "undone"

    def move(self, step):
        if step > 0 and len(self.pts()) < N_POINTS:
            self.message = f"pair {self.key} has {len(self.pts())} of {N_POINTS} points"
            return
        self.pending = None
        self.k = int(np.clip(self.k + step, 0, len(self.keys) - 1))
        self.message = ""

    # drawing
    def render(self):
        A, B = self.images()
        s = fit_scale(A.shape, B.shape, self.max_width)
        a = cv2.resize(A, (int(round(A.shape[1] * s)), int(round(A.shape[0] * s))), interpolation=cv2.INTER_AREA)
        b = cv2.resize(B, (int(round(B.shape[1] * s)), int(round(B.shape[0] * s))), interpolation=cv2.INTER_AREA)
        h = max(a.shape[0], b.shape[0])
        canvas = np.full((h + BAR, a.shape[1] + GAP + b.shape[1], 3), 40, np.uint8)
        canvas[BAR:BAR + a.shape[0], :a.shape[1]] = a
        canvas[BAR:BAR + b.shape[0], a.shape[1] + GAP:] = b
        ox = a.shape[1] + GAP

        def mark(x, y, off, color, label):
            p = (int(round((x + 0.5) * s - 0.5)) + off, int(round((y + 0.5) * s - 0.5)) + BAR)
            cv2.drawMarker(canvas, p, color, cv2.MARKER_CROSS, 18, 2)
            cv2.putText(canvas, label, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        for i, (x, y, x2, y2) in enumerate(self.pts()):
            mark(x, y, 0, LEFT_COLOR, str(i + 1))
            mark(x2, y2, ox, RIGHT_COLOR, str(i + 1))
        if self.pending is not None:
            mark(*self.pending, 0, PENDING, "?")
        fa, fb = pair_frames(self.key, len(self.frames))
        status = (f"pair {self.key} (frame {fa} | frame {fb})  {len(self.pts())}/{N_POINTS}   "
                  f"[{self.k + 1}/{len(self.keys)}]   {self.message}")
        cv2.putText(canvas, status, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
        return canvas, s

    def render_zoom(self):
        side, cx, cy = self.hover
        img = self.images()[side]
        x0, y0 = int(round(cx)) - ZOOM_HALF, int(round(cy)) - ZOOM_HALF
        n = 2 * ZOOM_HALF + 1
        crop = np.zeros((n, n, 3), np.uint8)
        ys, xs = slice(max(y0, 0), min(y0 + n, img.shape[0])), slice(max(x0, 0), min(x0 + n, img.shape[1]))
        crop[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = img[ys, xs]
        z = cv2.resize(crop, (n * ZOOM_SCALE, n * ZOOM_SCALE), interpolation=cv2.INTER_NEAREST)
        c = ZOOM_HALF * ZOOM_SCALE
        cv2.rectangle(z, (c, c), (c + ZOOM_SCALE - 1, c + ZOOM_SCALE - 1), (0, 255, 255), 1)
        for i, (x, y, x2, y2) in enumerate(self.pts()):
            px, py = (x, y) if side == 0 else (x2, y2)
            u, v = int(round(px)) - x0, int(round(py)) - y0
            if 0 <= u < n and 0 <= v < n:
                cv2.rectangle(z, (u * ZOOM_SCALE, v * ZOOM_SCALE), ((u + 1) * ZOOM_SCALE - 1, (v + 1) * ZOOM_SCALE - 1),
                              LEFT_COLOR if side == 0 else RIGHT_COLOR, 2)
        label = f"{'LEFT' if side == 0 else 'RIGHT'} frame  x={int(round(cx))} y={int(round(cy))}"
        cv2.putText(z, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return z


def render_help(canvas):
    """The help page, drawn over the dimmed frames."""
    out = (canvas * 0.25).astype(np.uint8)
    size = lambda t, k, bold: cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, k, 2 if bold else 1)[0]   # noqa: E731
    k = min(1.0, (out.shape[1] - 40) / max(size(*h)[0] for h in HELP), (out.shape[0] - 20) / (30 * len(HELP)))
    x = int((out.shape[1] - k * max(size(*h)[0] for h in HELP)) / 2)
    y = int((out.shape[0] - k * 30 * len(HELP)) / 2)
    for text, scale, bold in HELP:
        y += int(30 * k)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale * k, (80, 220, 255) if bold else (245, 245, 245),
                    2 if bold else 1, cv2.LINE_AA)
    return out


def show_as_app():
    """macOS only: make this process a normal app, so that it is in the Dock and in Cmd+Tab, and bring it to
    the front. A Python process started from a terminal may otherwise stay hidden there."""
    if sys.platform != "darwin":
        return
    try:
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("AppKit"))
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
        send = lambda kind, *types: ctypes.CFUNCTYPE(kind, ctypes.c_void_p, ctypes.c_void_p, *types)(   # noqa: E731
            ("objc_msgSend", objc))
        sel = lambda name: objc.sel_registerName(name)                                               # noqa: E731
        app = send(ctypes.c_void_p)(objc.objc_getClass(b"NSApplication"), sel(b"sharedApplication"))
        send(ctypes.c_bool, ctypes.c_long)(app, sel(b"setActivationPolicy:"), 0)            # 0: regular app
        send(None, ctypes.c_bool)(app, sel(b"activateIgnoringOtherApps:"), True)
    except (OSError, AttributeError, TypeError) as e:
        print(f"note: could not bring the windows to the front ({e})")


def run(marker):
    state = {"scale": 1.0, "frozen": False, "help": True}

    def on_frames(event, u, v, flags, param):
        if state["help"]:                                    # the first click only closes the help page
            state["help"] = event != cv2.EVENT_LBUTTONUP
            return
        A, _ = marker.images()
        hit = screen_to_frame(u, v, state["scale"], A.shape[1])
        if hit is None:
            return
        side, x, y = hit
        if event == cv2.EVENT_MOUSEMOVE:
            if not state["frozen"]:
                marker.hover = (side, x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            state["frozen"] = False
            marker.hover = (side, x, y)
            marker.click(side, round(x, 1), round(y, 1))

    def on_zoom(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and not state["help"]:
            side, cx, cy = marker.hover
            x, y = zoom_to_frame(u, v, (cx, cy))
            marker.click(side, float(x), float(y))
            state["frozen"] = False

    cv2.namedWindow("frames", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("zoom", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("frames", on_frames)
    cv2.setMouseCallback("zoom", on_zoom)
    show_as_app()
    while True:
        canvas, state["scale"] = marker.render()
        cv2.imshow("frames", render_help(canvas) if state["help"] else canvas)
        z = marker.render_zoom()
        if state["frozen"]:
            cv2.putText(z, "FROZEN - click here", (6, z.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("zoom", z)
        key = decode_key(cv2.waitKeyEx(30))
        if key in ("q", "esc") or cv2.getWindowProperty("frames", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key is None:
            continue
        if state["help"]:
            state["help"] = False
            continue
        actions = {"u": marker.undo, "n": lambda: marker.move(1), "p": lambda: marker.move(-1),
                   "r": lambda: (marker.points.update({marker.key: []}), setattr(marker, "pending", None)),
                   "s": lambda: save_points(marker.out, marker.points),
                   "h": lambda: state.update(help=True),
                   " ": lambda: state.update(frozen=not state["frozen"])}
        if key in actions:
            actions[key]()
    save_points(marker.out, marker.points)
    cv2.destroyAllWindows()
    missing = [k for k in marker.keys if len(marker.points.get(k, [])) < N_POINTS]
    print(f"saved {os.path.relpath(marker.out, ROOT)}" + (f"; pairs with fewer than {N_POINTS} points: {missing}" if missing else ""))


def main():
    p = argparse.ArgumentParser(description="Mark check points by hand.")
    p.add_argument("--set", help="frame set under frames/ (frames/<set>, saved to checkpoints/<set>.json)")
    p.add_argument("--frames", help="frame folder (instead of --set)")
    p.add_argument("--out", help="output JSON (default checkpoints/<set>.json)")
    p.add_argument("--first-last", action="store_true", help="one pair: the first and the last frame (E7)")
    p.add_argument("--pairs", nargs="+", help="mark only these pairs, e.g. --pairs 1-2")
    p.add_argument("--max-width", type=int, default=1800, help="width of the 'frames' window in screen pixels")
    a = p.parse_args()
    if not (a.set or a.frames):
        p.error("give --set or --frames")
    folder = a.frames or os.path.join(ROOT, "frames", a.set)
    out = a.out or os.path.join(ROOT, "checkpoints", f"{a.set or os.path.basename(folder.rstrip('/'))}.json")
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    if len(files) < 2:
        sys.exit(f"need at least two frames in {folder}")
    frames = [cv2.imread(f) for f in files]
    print(f"{len(frames)} frames, saving to {out}. Press h in the window for help, q to save and quit")
    keys = pair_keys(len(frames), a.first_last)
    if a.pairs:
        bad = [k for k in a.pairs if k not in keys]
        if bad:
            sys.exit(f"unknown pairs {bad}; this folder has {keys}")
        keys = a.pairs
    run(Marker(frames, keys, out, a.max_width))


if __name__ == "__main__":
    main()
