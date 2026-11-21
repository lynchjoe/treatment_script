# Experiment 1: threshold crossings at 3, 5 and 10 SD, all sweep runs, and the still holds

Written by `derive_exp1_crossings.py`; the same numbers are in `derived/exp1_crossings_all_runs.csv` and `derived/exp1_crossings_holds.csv`.

Threshold = μ_rest + k σ_rest over the quiet reference phase of the same run (all quiet pulses for k = 3, 5, 10; the fourth case leaves out the quiet pulses above 0.06). Crossing rule: each pass split at the logged zero crossing; walking outward from home, the first point where 2 consecutive pulses are over threshold, linearly interpolated; median [25th, 75th percentile] over the half-passes of one side. Sides are in the element-table frame. Translation in µm, rotation in degrees.

Counts per side, `c / h / n`: half-passes with a crossing / already over threshold at home (the 2 pulses nearest logged home are over threshold, no floor to leave; left out of the median) / never crossing inside the search limit. The three add up to the number of half-passes (20 per side in every run). `1st` is the number of half-passes whose single pulse nearest logged home is over threshold (it includes `h`).

Search limit: crossings are looked for within 1.5 mm / 1.5° of home, or the sweep extent when that is smaller (the ±0.5 mm, ±1 mm and ±1° runs). Nothing is extrapolated beyond it.

## 3 SD, all rest pulses

| run | motion | rate (Hz) | speed | extent | search limit | threshold | − side | − c / h / n (1st) | + side | + c / h / n (1st) | largest single crossing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 092106 | axial z | 100 | 5 mm/s | ±3 mm | 1.5 mm | 0.0838 | 72 [65, 80] | 18 / 2 / 0 (2) | 49 [35, 67] | 18 / 2 / 0 (2) | 108 µm |
| 093513 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0921 | 63 [52, 72] | 20 / 0 / 0 (1) | 55 [50, 74] | 20 / 0 / 0 (0) | 95 µm |
| 095704 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0902 | 54 [46, 69] | 20 / 0 / 0 (0) | 65 [51, 71] | 20 / 0 / 0 (0) | 105 µm |
| 095957 | axial z | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.1020 | 56 [49, 67] | 13 / 7 / 0 (7) | 50 [48, 60] | 13 / 7 / 0 (7) | 85 µm |
| 104705 | axial z | 100 | 0.2 mm/s | ±0.5 mm | 0.5 mm | 0.0867 | 58 [33, 71] | 20 / 0 / 0 (2) | 54 [44, 69] | 20 / 0 / 0 (2) | 97 µm |
| 094058 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0885 | 279 [170, 311] | 20 / 0 / 0 (0) | 319 [200, 328] | 20 / 0 / 0 (3) | 363 µm |
| 100826 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0946 | 319 [295, 329] | 20 / 0 / 0 (1) | 307 [301, 321] | 20 / 0 / 0 (2) | 359 µm |
| 101118 | lateral y | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.0984 | 266 [245, 324] | 20 / 0 / 0 (4) | 331 [304, 343] | 20 / 0 / 0 (1) | 353 µm |
| 105420 | lateral y | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.0960 | 260 [118, 310] | 20 / 0 / 0 (2) | 270 [183, 285] | 20 / 0 / 0 (3) | 340 µm |
| 093805 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0797 | 130 [84, 154] | 15 / 5 / 0 (6) | 106 [68, 200] | 15 / 5 / 0 (8) | 273 µm |
| 100244 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0841 | 70 [46, 124] | 15 / 5 / 0 (5) | 109 [62, 144] | 15 / 5 / 0 (7) | 281 µm |
| 100538 | lateral x | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.0977 | 95 [70, 136] | 9 / 11 / 0 (12) | 202 [166, 267] | 14 / 6 / 0 (14) | 321 µm |
| 105001 | lateral x | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.0976 | 116 [42, 151] | 20 / 0 / 0 (0) | 95 [72, 117] | 20 / 0 / 0 (0) | 293 µm |
| 094352 | rotation about z | 100 | 2 deg/s | ±2 deg | 1.5 deg | 0.0944 | 0.151 [0.108, 0.177] | 9 / 11 / 0 (14) | 0.068 [0.051, 0.090] | 16 / 4 / 0 (9) | 0.197° |
| 101406 | rotation about z | 100 | 1 deg/s | ±2 deg | 1.5 deg | 0.0846 | 0.036 [0.029, 0.048] | 6 / 14 / 0 (17) | 0.009 [0.009, 0.009] | 1 / 19 / 0 (19) | 0.059° |
| 101619 | rotation about z | 10 | 1 deg/s | ±2 deg | 1.5 deg | 0.1095 | 0.135 [0.035, 0.178] | 9 / 11 / 0 (15) | 0.185 [0.158, 0.202] | 6 / 14 / 0 (20) | 0.224° |
| 105901 | rotation about z | 100 | 0.2 deg/s | ±0.5 deg | 0.5 deg | 0.0942 | 0.031 [0.023, 0.100] | 18 / 2 / 0 (5) | 0.030 [0.012, 0.075] | 15 / 5 / 0 (7) | 0.175° |

## 5 SD, all rest pulses

| run | motion | rate (Hz) | speed | extent | search limit | threshold | − side | − c / h / n (1st) | + side | + c / h / n (1st) | largest single crossing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 092106 | axial z | 100 | 5 mm/s | ±3 mm | 1.5 mm | 0.1276 | 85 [73, 96] | 19 / 1 / 0 (1) | 71 [53, 81] | 20 / 0 / 0 (0) | 119 µm |
| 093513 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.1419 | 80 [71, 84] | 20 / 0 / 0 (0) | 73 [63, 91] | 20 / 0 / 0 (0) | 128 µm |
| 095704 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.1387 | 70 [58, 79] | 20 / 0 / 0 (0) | 74 [68, 85] | 20 / 0 / 0 (0) | 111 µm |
| 095957 | axial z | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.1569 | 68 [59, 75] | 17 / 3 / 0 (3) | 68 [61, 87] | 18 / 2 / 0 (2) | 93 µm |
| 104705 | axial z | 100 | 0.2 mm/s | ±0.5 mm | 0.5 mm | 0.1326 | 70 [58, 77] | 20 / 0 / 0 (0) | 69 [59, 79] | 20 / 0 / 0 (2) | 101 µm |
| 094058 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.1358 | 396 [381, 407] | 20 / 0 / 0 (0) | 408 [389, 445] | 20 / 0 / 0 (1) | 453 µm |
| 100826 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.1459 | 425 [411, 435] | 20 / 0 / 0 (0) | 419 [400, 442] | 20 / 0 / 0 (0) | 460 µm |
| 101118 | lateral y | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.1511 | 408 [377, 432] | 20 / 0 / 0 (1) | 421 [400, 435] | 20 / 0 / 0 (0) | 462 µm |
| 105420 | lateral y | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.1482 | 385 [333, 394] | 20 / 0 / 0 (1) | 395 [365, 424] | 20 / 0 / 0 (0) | 441 µm |
| 093805 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.1211 | 147 [109, 278] | 18 / 2 / 0 (3) | 113 [97, 230] | 18 / 2 / 0 (5) | 348 µm |
| 100244 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.1295 | 114 [68, 261] | 15 / 5 / 0 (5) | 88 [57, 163] | 16 / 4 / 0 (5) | 332 µm |
| 100538 | lateral x | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.1505 | 276 [169, 312] | 11 / 9 / 0 (11) | 263 [203, 333] | 15 / 5 / 0 (12) | 474 µm |
| 105001 | lateral x | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.1502 | 185 [136, 214] | 20 / 0 / 0 (0) | 189 [109, 225] | 20 / 0 / 0 (0) | 367 µm |
| 094352 | rotation about z | 100 | 2 deg/s | ±2 deg | 1.5 deg | 0.1461 | 0.139 [0.057, 0.181] | 12 / 8 / 0 (9) | 0.094 [0.085, 0.111] | 16 / 4 / 0 (5) | 0.225° |
| 101406 | rotation about z | 100 | 1 deg/s | ±2 deg | 1.5 deg | 0.1298 | 0.050 [0.041, 0.064] | 9 / 11 / 0 (15) | 0.012 [0.011, 0.013] | 2 / 18 / 0 (18) | 0.182° |
| 101619 | rotation about z | 10 | 1 deg/s | ±2 deg | 1.5 deg | 0.1675 | 0.172 [0.124, 0.220] | 15 / 5 / 0 (14) | 0.216 [0.191, 0.261] | 11 / 9 / 0 (18) | 0.338° |
| 105901 | rotation about z | 100 | 0.2 deg/s | ±0.5 deg | 0.5 deg | 0.1451 | 0.077 [0.028, 0.150] | 19 / 1 / 0 (1) | 0.151 [0.106, 0.239] | 19 / 1 / 0 (2) | 0.297° |

## 10 SD, all rest pulses

| run | motion | rate (Hz) | speed | extent | search limit | threshold | − side | − c / h / n (1st) | + side | + c / h / n (1st) | largest single crossing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 092106 | axial z | 100 | 5 mm/s | ±3 mm | 1.5 mm | 0.2368 | 122 [102, 133] | 20 / 0 / 0 (0) | 100 [92, 106] | 20 / 0 / 0 (0) | 146 µm |
| 093513 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.2666 | 105 [87, 116] | 20 / 0 / 0 (0) | 110 [94, 118] | 20 / 0 / 0 (0) | 148 µm |
| 095704 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.2600 | 101 [91, 106] | 20 / 0 / 0 (0) | 109 [94, 121] | 20 / 0 / 0 (0) | 138 µm |
| 095957 | axial z | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.2943 | 97 [95, 107] | 20 / 0 / 0 (0) | 100 [95, 113] | 20 / 0 / 0 (0) | 147 µm |
| 104705 | axial z | 100 | 0.2 mm/s | ±0.5 mm | 0.5 mm | 0.2473 | 82 [76, 88] | 20 / 0 / 0 (0) | 93 [85, 101] | 20 / 0 / 0 (0) | 111 µm |
| 094058 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.2542 | 557 [527, 568] | 20 / 0 / 0 (0) | 594 [560, 609] | 20 / 0 / 0 (0) | 651 µm |
| 100826 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.2743 | 603 [595, 614] | 20 / 0 / 0 (0) | 629 [610, 639] | 20 / 0 / 0 (0) | 675 µm |
| 101118 | lateral y | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.2827 | 599 [584, 613] | 20 / 0 / 0 (0) | 666 [660, 670] | 20 / 0 / 0 (0) | 679 µm |
| 105420 | lateral y | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.2787 | 586 [558, 601] | 20 / 0 / 0 (0) | 659 [641, 672] | 20 / 0 / 0 (0) | 675 µm |
| 093805 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.2245 | 352 [172, 386] | 20 / 0 / 0 (0) | 383 [119, 439] | 20 / 0 / 0 (0) | 541 µm |
| 100244 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.2427 | 294 [77, 393] | 18 / 2 / 0 (2) | 184 [110, 504] | 19 / 1 / 0 (2) | 639 µm |
| 100538 | lateral x | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.2826 | 399 [307, 426] | 20 / 0 / 0 (3) | 598 [433, 659] | 19 / 1 / 0 (6) | 711 µm |
| 105001 | lateral x | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.2819 | 296 [207, 427] | 20 / 0 / 0 (0) | 491 [418, 536] | 20 / 0 / 0 (0) | 767 µm |
| 094352 | rotation about z | 100 | 2 deg/s | ±2 deg | 1.5 deg | 0.2752 | 0.171 [0.041, 0.214] | 18 / 2 / 0 (2) | 0.120 [0.095, 0.153] | 20 / 0 / 0 (1) | 0.253° |
| 101406 | rotation about z | 100 | 1 deg/s | ±2 deg | 1.5 deg | 0.2428 | 0.101 [0.065, 0.223] | 15 / 5 / 0 (7) | 0.019 [0.008, 0.025] | 11 / 9 / 0 (11) | 0.363° |
| 101619 | rotation about z | 10 | 1 deg/s | ±2 deg | 1.5 deg | 0.3124 | 0.381 [0.342, 0.456] | 20 / 0 / 0 (11) | 0.293 [0.262, 0.355] | 15 / 5 / 0 (14) | 0.484° |
| 105901 | rotation about z | 100 | 0.2 deg/s | ±0.5 deg | 0.5 deg | 0.2723 | 0.202 [0.166, 0.238] | 20 / 0 / 0 (0) | 0.282 [0.142, 0.335] | 20 / 0 / 0 (0) | 0.453° |

## 3 SD, slip pulses excluded

| run | motion | rate (Hz) | speed | extent | search limit | threshold | − side | − c / h / n (1st) | + side | + c / h / n (1st) | largest single crossing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 092106 | axial z | 100 | 5 mm/s | ±3 mm | 1.5 mm | 0.0243 | 33 [25, 43] | 13 / 7 / 0 (7) | 27 [21, 36] | 7 / 13 / 0 (14) | 62 µm |
| 093513 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0206 | 23 [16, 31] | 17 / 3 / 0 (6) | 24 [12, 43] | 16 / 4 / 0 (7) | 54 µm |
| 095704 | axial z | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0222 | 22 [15, 32] | 16 / 4 / 0 (5) | 12 [9, 14] | 17 / 3 / 0 (5) | 51 µm |
| 095957 | axial z | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.0217 | 21 [13, 34] | 4 / 16 / 0 (16) | 12 [11, 13] | 2 / 18 / 0 (18) | 60 µm |
| 104705 | axial z | 100 | 0.2 mm/s | ±0.5 mm | 0.5 mm | 0.0235 | 10 [6, 20] | 16 / 4 / 0 (8) | 17 [7, 31] | 18 / 2 / 0 (9) | 37 µm |
| 094058 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0240 | 65 [42, 92] | 15 / 5 / 0 (6) | 97 [49, 108] | 11 / 9 / 0 (11) | 146 µm |
| 100826 | lateral y | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0215 | 62 [49, 92] | 19 / 1 / 0 (5) | 47 [39, 72] | 18 / 2 / 0 (7) | 127 µm |
| 101118 | lateral y | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.0226 | 83 [69, 102] | 12 / 8 / 0 (8) | 52 [41, 64] | 8 / 12 / 0 (12) | 139 µm |
| 105420 | lateral y | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.0200 | 15 [9, 25] | 11 / 9 / 0 (9) | 11 [2, 16] | 12 / 8 / 0 (11) | 39 µm |
| 093805 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0225 | 16 [12, 55] | 7 / 13 / 0 (15) | 46 [11, 50] | 7 / 13 / 0 (16) | 80 µm |
| 100244 | lateral x | 100 | 1 mm/s | ±3 mm | 1.5 mm | 0.0210 | 31 [18, 41] | 10 / 10 / 0 (14) | 37 [27, 62] | 11 / 9 / 0 (15) | 105 µm |
| 100538 | lateral x | 10 | 1 mm/s | ±3 mm | 1.5 mm | 0.0248 | 47 [47, 47] | 1 / 19 / 0 (19) | 89 [70, 106] | 4 / 16 / 0 (20) | 116 µm |
| 105001 | lateral x | 100 | 0.2 mm/s | ±1 mm | 1 mm | 0.0204 | 16 [7, 30] | 8 / 12 / 0 (12) | 19 [5, 29] | 12 / 8 / 0 (10) | 46 µm |
| 094352 | rotation about z | 100 | 2 deg/s | ±2 deg | 1.5 deg | 0.0207 | none | 0 / 20 / 0 (20) | 0.038 [0.038, 0.038] | 1 / 19 / 0 (20) | 0.038° |
| 101406 | rotation about z | 100 | 1 deg/s | ±2 deg | 1.5 deg | 0.0219 | none | 0 / 20 / 0 (20) | none | 0 / 20 / 0 (20) | none |
| 101619 | rotation about z | 10 | 1 deg/s | ±2 deg | 1.5 deg | 0.0258 | 0.004 [0.004, 0.004] | 1 / 19 / 0 (19) | none | 0 / 20 / 0 (20) | 0.004° |
| 105901 | rotation about z | 100 | 0.2 deg/s | ±0.5 deg | 0.5 deg | 0.0228 | 0.014 [0.009, 0.016] | 5 / 15 / 0 (17) | 0.009 [0.005, 0.013] | 4 / 16 / 0 (19) | 0.043° |

## Summary per motion: range of the per-side medians over runs

Each run gives two per-side medians (− and +). In brackets: sides that have a median, of all sides. Half-pass totals: with a crossing / over at home / never, summed over the runs of that motion.

| motion | case | all runs | 100 Hz, 1 mm/s (1 °/s) runs | half-passes c / h / n, all runs |
|---|---|---|---|---|
| axial z | 3 SD, all rest pulses | 49–72 µm (10 of 10 sides) | 54–65 µm (4 of 4 sides) | 182 / 18 / 0 of 200 |
| axial z | 5 SD, all rest pulses | 68–85 µm (10 of 10 sides) | 70–80 µm (4 of 4 sides) | 194 / 6 / 0 of 200 |
| axial z | 10 SD, all rest pulses | 82–122 µm (10 of 10 sides) | 101–110 µm (4 of 4 sides) | 200 / 0 / 0 of 200 |
| axial z | 3 SD, slip pulses excluded | 10–33 µm (10 of 10 sides) | 12–24 µm (4 of 4 sides) | 126 / 74 / 0 of 200 |
| lateral y | 3 SD, all rest pulses | 260–331 µm (8 of 8 sides) | 279–319 µm (4 of 4 sides) | 160 / 0 / 0 of 160 |
| lateral y | 5 SD, all rest pulses | 385–425 µm (8 of 8 sides) | 396–425 µm (4 of 4 sides) | 160 / 0 / 0 of 160 |
| lateral y | 10 SD, all rest pulses | 557–666 µm (8 of 8 sides) | 557–629 µm (4 of 4 sides) | 160 / 0 / 0 of 160 |
| lateral y | 3 SD, slip pulses excluded | 11–97 µm (8 of 8 sides) | 47–97 µm (4 of 4 sides) | 106 / 54 / 0 of 160 |
| lateral x | 3 SD, all rest pulses | 70–202 µm (8 of 8 sides) | 70–130 µm (4 of 4 sides) | 123 / 37 / 0 of 160 |
| lateral x | 5 SD, all rest pulses | 88–276 µm (8 of 8 sides) | 88–147 µm (4 of 4 sides) | 133 / 27 / 0 of 160 |
| lateral x | 10 SD, all rest pulses | 184–598 µm (8 of 8 sides) | 184–383 µm (4 of 4 sides) | 156 / 4 / 0 of 160 |
| lateral x | 3 SD, slip pulses excluded | 16–89 µm (8 of 8 sides) | 16–46 µm (4 of 4 sides) | 60 / 100 / 0 of 160 |
| rotation about z | 3 SD, all rest pulses | 0.009–0.185° (8 of 8 sides) | 0.009–0.036° (2 of 2 sides) | 80 / 80 / 0 of 160 |
| rotation about z | 5 SD, all rest pulses | 0.012–0.216° (8 of 8 sides) | 0.012–0.050° (2 of 2 sides) | 103 / 57 / 0 of 160 |
| rotation about z | 10 SD, all rest pulses | 0.019–0.381° (8 of 8 sides) | 0.019–0.101° (2 of 2 sides) | 139 / 21 / 0 of 160 |
| rotation about z | 3 SD, slip pulses excluded | 0.004–0.038° (4 of 8 sides) | none (0 of 2 sides) | 11 / 149 / 0 of 160 |

## Still holds against the thresholds of the same run

Hold value: median of the normalized distance over the last 10 s of the hold. Levels are the planned offsets in the element-table frame; every offset level has 3 visits. Cells give the number of holds whose median is over the threshold.

### lateral x holds (run 114739)

Thresholds: 3 SD, all rest pulses 0.0944, 5 SD, all rest pulses 0.1454, 10 SD, all rest pulses 0.2730, 3 SD, slip pulses excluded 0.0216.

| level | holds | logged offset | hold medians | over 10 SD | over 5 SD | over 3 SD | over 3 SD, slip excluded |
|---|---|---|---|---|---|---|---|
| -0.4 mm | 3 | -448 to -416 µm | 0.212–0.294 | 1 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| -0.3 mm | 3 | -312 to -304 µm | 0.108–0.141 | 0 of 3 | 0 of 3 | 3 of 3 | 3 of 3 |
| -0.2 mm | 3 | -210 to -199 µm | 0.109–0.139 | 0 of 3 | 0 of 3 | 3 of 3 | 3 of 3 |
| -0.1 mm | 3 | -116 to -79 µm | 0.037–0.086 | 0 of 3 | 0 of 3 | 0 of 3 | 3 of 3 |
| home | 25 | -72 to +81 µm | 0.012–0.088 | 0 of 25 | 0 of 25 | 0 of 25 | 13 of 25 |
| +0.1 mm | 3 | +76 to +146 µm | 0.025–0.042 | 0 of 3 | 0 of 3 | 0 of 3 | 3 of 3 |
| +0.2 mm | 3 | +240 to +284 µm | 0.081–0.092 | 0 of 3 | 0 of 3 | 0 of 3 | 3 of 3 |
| +0.3 mm | 3 | +316 to +342 µm | 0.100–0.135 | 0 of 3 | 0 of 3 | 3 of 3 | 3 of 3 |
| +0.4 mm | 3 | +373 to +399 µm | 0.139–0.144 | 0 of 3 | 0 of 3 | 3 of 3 | 3 of 3 |

### rotation about z holds (run 120058)

Thresholds: 3 SD, all rest pulses 0.0887, 5 SD, all rest pulses 0.1366, 10 SD, all rest pulses 0.2562, 3 SD, slip pulses excluded 0.0202.

| level | holds | logged offset | hold medians | over 10 SD | over 5 SD | over 3 SD | over 3 SD, slip excluded |
|---|---|---|---|---|---|---|---|
| -0.3 deg | 3 | -0.299 to -0.293° | 0.148–0.160 | 0 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| -0.2 deg | 3 | -0.203 to -0.202° | 0.075–0.714 | 1 of 3 | 1 of 3 | 2 of 3 | 3 of 3 |
| -0.1 deg | 3 | -0.105 to -0.103° | 0.027–0.030 | 0 of 3 | 0 of 3 | 0 of 3 | 3 of 3 |
| home | 19 | -0.005 to +0.005° | 0.013–0.032 | 0 of 19 | 0 of 19 | 0 of 19 | 4 of 19 |
| +0.1 deg | 3 | +0.092 to +0.104° | 0.038–0.074 | 0 of 3 | 0 of 3 | 0 of 3 | 3 of 3 |
| +0.2 deg | 3 | +0.195 to +0.202° | 0.111–0.187 | 0 of 3 | 1 of 3 | 3 of 3 | 3 of 3 |
| +0.3 deg | 3 | +0.294 to +0.296° | 0.336–0.358 | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |

