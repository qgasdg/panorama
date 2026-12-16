# E1a

Correct matches: adjacent pairs against the check-point homography (or RANSAC inliers if there are no check points), downscaled copies against the known transform. median_error, within_10px: transfer error of every match against the check-point H. _above, _below: matches above and below row 400 of the first frame (the near railing is below); far_miss: share of them with an error over 60 px.

| detector | pair | kp_a | kp_b | matches | correct | precision | truth | median_error | within_10px | matches_above | precision_above | matches_below | precision_below | far_miss_above | far_miss_below |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| harris | 0-1 | 1173 | 1003 | 298 | 201 | 0.674 | check-point H, 3.0 px | 1.41 | 0.876 | 182 | 0.846 | 116 | 0.405 | 0.0495 | 0.138 |
| harris | 1-2 | 1003 | 727 | 206 | 111 | 0.539 | check-point H, 3.0 px | 2.92 | 0.845 | 127 | 0.646 | 79 | 0.367 | 0.102 | 0.101 |
| harris | down 1.5x | 1004 | 640 | 59 | 33 | 0.559 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| harris | down 2.0x | 1004 | 466 | 28 | 5 | 0.179 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| harris | down 3.0x | 1004 | 234 | 24 | 0 | 0 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| sift | 0-1 | 1252 | 1222 | 244 | 110 | 0.451 | check-point H, 3.0 px | 3.8 | 0.68 | 114 | 0.781 | 130 | 0.162 | 0.0877 | 0.431 |
| sift | 1-2 | 1222 | 1052 | 175 | 65 | 0.371 | check-point H, 3.0 px | 4.64 | 0.634 | 70 | 0.714 | 105 | 0.143 | 0.0857 | 0.505 |
| sift | down 1.5x | 1220 | 573 | 437 | 333 | 0.762 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| sift | down 2.0x | 1220 | 340 | 318 | 259 | 0.814 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
| sift | down 3.0x | 1220 | 202 | 186 | 130 | 0.699 | test_pairs.py, 2 px |  |  |  |  |  |  |  |  |
