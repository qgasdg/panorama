# descriptor

SIFT, refit, 200 RANSAC seeds. error_checkpoints: checkpoints/set1.json; error_foreground: checkpoints/set1_foreground.json (near railing); error_all: both, weighted by point count. inliers_lower_share: inliers below 5/9 of the height.

| descriptor | pair | inliers_mean | inliers_lower_share | error_checkpoints_mean | error_checkpoints_std | error_foreground_mean | error_foreground_std | error_all_mean |
|---|---|---|---|---|---|---|---|---|
| lecture | 0-1 | 94.3 | 0.317 | 1.59 | 0.291 |  |  |  |
| lecture | 1-2 | 77.4 | 0.535 | 1.54 | 0.205 | 34 | 0.229 | 10.8 |
| interp | 0-1 | 113 | 0.365 | 1.7 | 0.281 |  |  |  |
| interp | 1-2 | 88.9 | 0.474 | 1.51 | 0.147 | 34 | 0.294 | 10.8 |
| final | 0-1 | 152 | 0.383 | 1.63 | 0.228 |  |  |  |
| final | 1-2 | 108 | 0.437 | 1.47 | 0.0456 | 33.9 | 0.167 | 10.7 |
