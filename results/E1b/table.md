# E1b

SIFT variants on the test copies of the middle frame (test_pairs.py, 2 px). study add: improvements added one at a time (cumulative). study remove: each improvement taken out of the final version.

| study | variant | pair | matches | correct | precision |
|---|---|---|---|---|---|
| add | lecture baseline | down 1.5x | 175 | 49 | 0.28 |
| add | lecture baseline | down 2.0x | 304 | 231 | 0.76 |
| add | lecture baseline | down 3.0x | 110 | 26 | 0.236 |
| add | lecture baseline | rot 15 | 239 | 164 | 0.686 |
| add | lecture baseline | rot 30 | 578 | 487 | 0.843 |
| add | lecture baseline | rot 90 | 671 | 607 | 0.905 |
| add | + orientation peak interpolation | down 1.5x | 152 | 44 | 0.289 |
| add | + orientation peak interpolation | down 2.0x | 329 | 240 | 0.729 |
| add | + orientation peak interpolation | down 3.0x | 96 | 27 | 0.281 |
| add | + orientation peak interpolation | rot 15 | 367 | 295 | 0.804 |
| add | + orientation peak interpolation | rot 30 | 582 | 492 | 0.845 |
| add | + orientation peak interpolation | rot 90 | 662 | 603 | 0.911 |
| add | + scale-proportional window | down 1.5x | 437 | 333 | 0.762 |
| add | + scale-proportional window | down 2.0x | 318 | 259 | 0.814 |
| add | + scale-proportional window | down 3.0x | 186 | 130 | 0.699 |
| add | + scale-proportional window | rot 15 | 378 | 316 | 0.836 |
| add | + scale-proportional window | rot 30 | 575 | 491 | 0.854 |
| add | + scale-proportional window | rot 90 | 650 | 604 | 0.929 |
| remove | final | down 1.5x | 437 | 333 | 0.762 |
| remove | final | down 2.0x | 318 | 259 | 0.814 |
| remove | final | down 3.0x | 186 | 130 | 0.699 |
| remove | final | rot 15 | 378 | 316 | 0.836 |
| remove | final | rot 30 | 575 | 491 | 0.854 |
| remove | final | rot 90 | 650 | 604 | 0.929 |
| remove | final - interp_peak | down 1.5x | 452 | 328 | 0.726 |
| remove | final - interp_peak | down 2.0x | 301 | 242 | 0.804 |
| remove | final - interp_peak | down 3.0x | 204 | 128 | 0.627 |
| remove | final - interp_peak | rot 15 | 261 | 203 | 0.778 |
| remove | final - interp_peak | rot 30 | 573 | 490 | 0.855 |
| remove | final - interp_peak | rot 90 | 642 | 605 | 0.942 |
| remove | final - scale_window | down 1.5x | 152 | 44 | 0.289 |
| remove | final - scale_window | down 2.0x | 329 | 240 | 0.729 |
| remove | final - scale_window | down 3.0x | 96 | 27 | 0.281 |
| remove | final - scale_window | rot 15 | 367 | 295 | 0.804 |
| remove | final - scale_window | rot 30 | 582 | 492 | 0.845 |
| remove | final - scale_window | rot 90 | 662 | 603 | 0.911 |
