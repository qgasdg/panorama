# E1a

Correct matches: adjacent pairs against the check-point homography (or RANSAC inliers if there are no check points), downscaled copies against the known transform. median_error, within_10px: transfer error of every match against the check-point H. _above, _below: matches above and below row 400 of the first frame (the near railing is below); far_miss: share of them with an error over 60 px.

| detector | pair | kp_a | kp_b | matches | correct | precision | truth | median_error | within_10px | matches_above | precision_above | matches_below | precision_below | far_miss_above | far_miss_below |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| harris | 0-1 | 1173 | 1003 | 268 | 186 | 0.694 | check-point H, 3.0 px | 1.32 | 0.869 | 174 | 0.839 | 94 | 0.426 | 0.046 | 0.138 |
| harris | 1-2 | 1003 | 727 | 190 | 92 | 0.484 | check-point H, 3.0 px | 3.09 | 0.789 | 116 | 0.56 | 74 | 0.365 | 0.181 | 0.135 |
| harris | down 1.5x | 1004 | 640 | 61 | 37 | 0.607 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| harris | down 2.0x | 1004 | 466 | 33 | 4 | 0.121 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| harris | down 3.0x | 1004 | 234 | 26 | 0 | 0 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| sift | 0-1 | 1252 | 1222 | 194 | 75 | 0.387 | check-point H, 3.0 px | 6.19 | 0.521 | 89 | 0.697 | 105 | 0.124 | 0.191 | 0.657 |
| sift | 1-2 | 1222 | 1052 | 156 | 44 | 0.282 | check-point H, 3.0 px | 7.71 | 0.519 | 42 | 0.738 | 114 | 0.114 | 0.0714 | 0.596 |
| sift | down 1.5x | 1220 | 573 | 175 | 49 | 0.28 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| sift | down 2.0x | 1220 | 340 | 304 | 231 | 0.76 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| sift | down 3.0x | 1220 | 202 | 110 | 26 | 0.236 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
