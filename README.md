# Panorama

A panorama built from frames extracted from a smartphone video.\
(2026-2 Computer Vision term project, [report](report/report.pdf))

## Installation

macOS, Python 3.13.7

```bash
git clone https://github.com/qgasdg/panorama.git
cd panorama
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### One experiment

```bash
python run_experiments.py --exp E4
```

| Flag | Experiment | Compares |
|---|---|---|
| `--exp E1a` | Detector | Harris vs. SIFT (adjacent frames, copies downscaled 1.5×, 2×, 3×) |
| `--exp E1b` | SIFT improvements | Adding improvements to the lecture descriptor one at a time, then removing each |
| `--exp E2` | Ratio test | off / 0.6 / 0.75 / 0.9 |
| `--exp E3` | Homography | 4-point vs. refit, with and without coordinate normalization (200 RANSAC seeds) |
| `--exp E4` | RANSAC | 20 / 100 / 500 iterations × τ = 1 / 3 / 10 px (10 seeds) |
| `--exp E5` | Warping | Forward vs. inverse, nearest vs. bilinear |
| `--exp E6` | Blending | Band width 0 / 10 / 50 / 200 px, overlap, lecture |
| `--exp E7` | Frame interval | Every 5 / 15 / 30 / 60 frames (200 RANSAC seeds) |
| `--exp E8` | Reference frame | first vs. middle |
| `--exp E9` | Parallax | Set 2 |
| `--exp descriptor` | Final descriptor (supplementary) | lecture / interp / final on the adjacent pairs, refit, 200 seeds; pair 1-2 also scored on the near railing |
| `--exp orientation` | Orientation bins (supplementary) | How often true correspondences between adjacent frames fall into different 10° orientation bins |
| `--exp edge` | Edge rejection (supplementary, follow-up of E1a) | SIFT without / with Lowe's edge rejection (r = 10): adjacent pairs split at the railing, test copies, refit error over 200 seeds |
| `--exp tau` | τ with many and few matches (supplementary, follow-up of E4) | τ = 1 / 3 / 10 with all matches and a random quarter of them, with / without refit, 200 seeds |

Results go to `results/<experiment>/`: `table.json` (every number and the settings used),
`table.md` (the same table), and the figures. `results/E1a/timing.json` holds the detection time per frame;
it depends on the machine, so it is kept out of `table.json`.

### All experiments

Runs E1a–E9 and the four supplementary experiments with the default settings. It takes about 10 minutes,
most of it E7.

```bash
python run_experiments.py --exp all
```

The results of all experiments with the final settings are kept separately in `results/final_settings/`.

```bash
python run_experiments.py --exp all --descriptor final --refit --band 50 --results results/final_settings
```

### Final panorama

```bash
python run_experiments.py --exp final --detector sift --descriptor final --refit --band 50
```

Output: `results/final/set1_sift_final/panorama.jpg`.
The other folders in `results/final/` (`set1_sift_lecture`, `set1_sift_interp`, `set1_harris_final`)
are for comparing settings. Folder names follow `<set>_<detector>_<descriptor>`.

### Pipeline settings

These apply to every experiment, except for the one setting that the experiment varies.

| Flag | Default (lecture) | Final | Meaning |
|---|---|---|---|
| `--set` | `set1` | `set1` | Frames in `frames/<set>/` (E9 always uses `set2`) |
| `--detector` | `sift` | `sift` | `sift` or `harris` |
| `--descriptor` | `lecture` | `final` | `lecture`, `interp` (orientation peak interpolation), `final` (peak interpolation + scale-proportional window) |
| `--ratio` | `0.75` | `0.75` | Ratio test threshold, or `off` |
| `--iters`, `--tau` | `500`, `3` | `500`, `3` | RANSAC iterations, inlier threshold (px) |
| `--refit` | off | on | Re-solve H on all inliers |
| `--normalize` | off | off | Coordinate normalization in the DLT (Hartley) |
| `--reference` | `middle` | `middle` | Reference frame: `first`, `middle`, or an index |
| `--band` | `lecture` | `50` | Blending: `lecture` (α = 0.5 over the overlap), `overlap` (linear over the whole overlap), or a band width in px. The panoramas of E4 and E8 always use 50 px |
| `--seed` | `0` | `0` | RANSAC seed (E3, E4 and E7 loop over their own seeds) |
| `--results` | `results` | | Output folder |

### Reproducibility

RANSAC is seeded with `--seed`.

## Rebuilding the data

### Frame extraction

The videos are in `videos/`. `set1_full.mov` and `set2.mov` are the phone's original recordings (HEVC),
unchanged. The Set 1 recording sweeps about 111°, beyond the 60–80° of the protocol, so `set1.mov` keeps frames 113–393 (about 64°):

```bash
ffmpeg -i videos/set1_full.mov -vf "select=between(n\,113\,393),setpts=N/FRAME_RATE/TB" -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -an videos/set1.mov
```

```bash
python extract_frames.py videos/set1.mov --set 1 -o frames/set1
python extract_frames.py videos/set2.mov --set 2 -o frames/set2
```

E7 frames are extracted once per interval (`videos/set1_e7.mp4` is made with the ffmpeg command
in the docstring at the top of `run_experiments.py`).

```bash
python extract_frames.py videos/set1_e7.mp4 --every 5 -o frames/set1_e7_every5
```

Extract `--every 15`, `--every 30` and `--every 60` the same way. If an HEVC `.mov` does not open,
add `--ffmpeg` (requires ffmpeg).

### Check points

Mark the same spot in both frames by hand. A help page opens first; press **h** to see it again.

![Marking a check point](docs/mark_checkpoints.jpg)

```bash
python tools/mark_checkpoints.py --set set1
python tools/mark_checkpoints.py --frames frames/set1_e7_every5 --first-last --out checkpoints/set1_e7.json
python tools/mark_checkpoints.py --set set1 --pairs 1-2 --out checkpoints/set1_foreground.json
```

## Repository layout

```
panorama/
├── docs/                      pictures for this README
├── pano/                      the pipeline (one module per step)
│   ├── filters.py             Gaussian blur, Sobel gradients, bilinear sampling
│   ├── harris.py              Harris corner detector (fixed scale)
│   ├── sift_detector.py       SIFT key-point detector (scale space, DoG, 26-neighbor extrema)
│   ├── sift_descriptor.py     SIFT descriptor (dominant orientation, 4x4x8 histograms, E1b options)
│   ├── matching.py            nearest-neighbor matching + ratio test
│   ├── homography.py          homography by DLT, normalization, transfer error
│   ├── ransac.py              RANSAC (refit and adaptive iterations as options)
│   ├── chaining.py            chaining pairwise H into the reference frame
│   ├── warping.py             inverse warping (bilinear), forward warping for comparison
│   └── blending.py            α blending
│
├── run_experiments.py         experiment runner: --exp E1a ... E9 | final | all
├── extract_frames.py          frame extraction + capture check (summary.json)
├── test_pairs.py              test pairs with a known answer (downscaled/rotated copies, E1a and E1b)
├── tools/
│   └── mark_checkpoints.py    GUI for marking check points by hand
├── figures/
│   └── ratio_test.py          ratio test illustration
│
├── videos/                    original videos
│   ├── set1_full.mov          Set 1, whole recording
│   ├── set1.mov               Set 1 (frames 113-393 of set1_full.mov)
│   ├── set1_e7.mp4            E7 segment (frames 213-393 of set1_full.mov)
│   └── set2.mov               Set 2, whole recording
├── frames/                    extracted frames
│   ├── set1/                  frame_000-002.jpg, manifest.csv, summary.json
│   ├── set2/                  Set 2: walking past a near object (E9)
│   └── set1_e7_every{5,15,30,60}/   E7: one folder per interval
├── checkpoints/               hand-marked correspondences on the scene beyond the railing (five per pair)
│   ├── set1.json              {"0-1": [[x, y, x', y'], ...], "1-2": ...}
│   ├── set1_foreground.json   two points on the near railing, pair 1-2 (supplementary, parallax)
│   ├── set2.json
│   └── set1_e7.json           E7: one pair, first and last frame
├── results/                   experiment results (written by the runner)
│   ├── E1a/ ... E9/           experiments with the default (lecture) settings
│   ├── descriptor/, orientation/, edge/, tau/   supplementary experiments
│   ├── final_settings/        experiments with the final settings
│   └── final/                 final panorama (set1_sift_final) and comparisons
│
├── report/
│   ├── report.pdf             the final report
│   ├── report.docx            the same report in Word
│   ├── figures/               figures of the report
│   └── make_figures.py        draws them from results/
│
├── requirements.txt
└── README.md
```
