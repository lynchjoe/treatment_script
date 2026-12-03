# Experiment 1 sweeps: is there direct evidence of a phantom oscillation?

Written by `check_exp1_sweep_oscillation.py` (method in its docstring). Residual = log10 of the normalized distance minus its median trend against logged position (bins of 0.02 mm / deg, one trend per pass direction), pulses within 1.5 mm / deg of logged home, isolated high pulses replaced by the local median. Spectra: Hann windows of 128 pulses (0.78 Hz bins), averaged over all gap-free pieces.

## (i) Spectral line in the distance residual

Line ratio = largest value of spectrum / local background (median within ±3 Hz) between 1.5 and 45 Hz. With this many averaged windows a ratio below about 1.5 is what noise alone gives; the control rows show it.

| run | motion | speed | pulses | windows | largest line ratio | at (Hz) | largest ratio in 5–7 Hz | at (Hz) | largest ratio in 9–10.5 Hz | pulses despiked |
|---|---|---|---|---|---|---|---|---|---|---|
| 100244 | lateral x | 1 mm/s | 5884 | 42 | 6.24 | 6.2 | 6.24 | 6.2 | 0.78 | 7.6 % |
| 105001 | lateral x | 0.2 mm/s | 19497 | 227 | 3.16 | 2.3 | 1.76 | 6.2 | 1.47 | 8.1 % |
| 101406 | rotation | 1 deg/s | 6003 | 60 | 1.94 | 5.5 | 1.94 | 5.5 | 0.74 | 7.0 % |
| 105901 | rotation | 0.2 deg/s | 10048 | 118 | 2.81 | 5.5 | 2.81 | 5.5 | 1.18 | 6.7 % |
| 093513 | axial z | 1 mm/s | 5968 | 57 | 2.26 | 1.6 | 0.76 | 6.2 | 1.08 | 6.0 % |
| 104705 | axial z | 0.2 mm/s | 9554 | 110 | 8.90 | 3.1 | 0.52 | 6.2 | 4.41 | 9.0 % |
| 100826 | lateral y | 1 mm/s | 5996 | 59 | 2.68 | 27.3 | 0.93 | 5.5 | 2.20 | 8.4 % |
| 105420 | lateral y | 0.2 mm/s | 19286 | 268 | 5.00 | 3.1 | 1.38 | 6.2 | 2.30 | 8.8 % |

Variance of the residual inside 5–7 Hz (decades² × 10⁴): despiked, with a 3-pulse running median instead (no single high pulse survives it), and the despiked value relative to the mean of the two controls at the same speed:

| run | motion | speed | despiked | 3-pulse median | relative to controls |
|---|---|---|---|---|---|
| 100244 | lateral x | 1 mm/s | 114.4 | 115.6 | 47× |
| 105001 | lateral x | 0.2 mm/s | 21.3 | 22.0 | 3× |
| 101406 | rotation | 1 deg/s | 16.6 | 16.1 | 7× |
| 105901 | rotation | 0.2 deg/s | 99.6 | 96.8 | 15× |
| 093513 | axial z | 1 mm/s | 2.4 | 2.8 | control |
| 104705 | axial z | 0.2 mm/s | 7.5 | 7.8 | control |
| 100826 | lateral y | 1 mm/s | 2.4 | 2.3 | control |
| 105420 | lateral y | 0.2 mm/s | 5.7 | 6.1 | control |

## (iii) Scatter of the residual at a given logged position, and where in frequency it sits

Robust SD (1.4826 MAD) of the log10 residual, in decades: with one trend for both pass directions, and with one per direction. Band columns: variance of the despiked residual per band, decades² × 10⁴ (below 1.5 Hz the 1.28 s window does not resolve).

| run | motion | speed | SD, common trend | SD, per-direction trend | 1.5–5 Hz | 5–10 Hz | 10–20 Hz | 20–50 Hz |
|---|---|---|---|---|---|---|---|---|
| 100244 | lateral x | 1 mm/s | 0.070 | 0.063 | 66.9 | 135.2 | 21.9 | 21.5 |
| 105001 | lateral x | 0.2 mm/s | 0.084 | 0.078 | 132.6 | 33.3 | 15.0 | 6.7 |
| 101406 | rotation | 1 deg/s | 0.078 | 0.042 | 51.9 | 25.7 | 10.5 | 4.9 |
| 105901 | rotation | 0.2 deg/s | 0.193 | 0.152 | 168.8 | 130.9 | 31.8 | 24.4 |
| 093513 | axial z | 1 mm/s | 0.019 | 0.018 | 19.9 | 5.8 | 5.4 | 6.9 |
| 104705 | axial z | 0.2 mm/s | 0.074 | 0.072 | 136.4 | 37.3 | 37.8 | 13.2 |
| 100826 | lateral y | 1 mm/s | 0.023 | 0.019 | 14.0 | 5.0 | 5.9 | 7.7 |
| 105420 | lateral y | 0.2 mm/s | 0.040 | 0.039 | 37.3 | 12.1 | 8.8 | 6.0 |

Ratio of each lateral x / rotation run to the mean of the two controls at the same speed:

| run | motion | speed | SD, per-direction trend | 1.5–5 Hz | 5–10 Hz | 10–20 Hz | 20–50 Hz |
|---|---|---|---|---|---|---|---|
| 100244 | lateral x | 1 mm/s | 3.46 | 3.9 | 25.1 | 3.9 | 3.0 |
| 105001 | lateral x | 0.2 mm/s | 1.41 | 1.5 | 1.3 | 0.6 | 0.7 |
| 101406 | rotation | 1 deg/s | 2.31 | 3.1 | 4.8 | 1.9 | 0.7 |
| 105901 | rotation | 0.2 deg/s | 2.74 | 1.9 | 5.3 | 1.4 | 2.5 |

Logged position of the single lowest pulse of each pass (`sweep_first_look.half_passes`), mean ± SD over the 10 passes of each direction, µm or mdeg:

| run | motion | speed | + going passes | − going passes |
|---|---|---|---|---|
| 100244 | lateral x | 1 mm/s | -13 ± 59 | +12 ± 76 |
| 105001 | lateral x | 0.2 mm/s | -11 ± 26 | +21 ± 42 |
| 101406 | rotation | 1 deg/s | -8 ± 59 | -24 ± 105 |
| 105901 | rotation | 0.2 deg/s | -33 ± 41 | +43 ± 39 |
| 093513 | axial z | 1 mm/s | -2 ± 28 | +9 ± 19 |
| 104705 | axial z | 0.2 mm/s | +2 ± 21 | +7 ± 20 |
| 100826 | lateral y | 1 mm/s | +14 ± 33 | +3 ± 25 |
| 105420 | lateral y | 0.2 mm/s | +8 ± 30 | +6 ± 38 |

## (ii) Spectral line in the arm log during the same passes

Per component: largest line ratio (frequency, Hz) and RMS between 1.5 and 45 Hz (µm for positions, mdeg for rotations). `p`, `rot`: logged phantom point and rotation vector (array frame). `tcp err`: `actual_tcp − commanded_tcp`. The swept component is marked *. Windows of 256 samples (0.49 Hz bins), linearly detrended.

| run | motion | speed | p x | p y | p z | rot x | rot y | rot z | tcp err x | tcp err y | tcp err z | tcp err rx | tcp err ry | tcp err rz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100244 | lateral x | 1 mm/s | *4.2 (2.0), 28 | 9.0 (2.0), 16 | 6.7 (2.9), 15 | 3.1 (2.0), 1.2 | 5.0 (2.9), 2.2 | 4.2 (2.0), 3.1 | *3.8 (2.0), 21 | 6.9 (2.9), 12 | 10.5 (2.0), 12 | 3.1 (2.0), 1.2 | 4.2 (2.0), 3.1 | 5.0 (2.9), 2.2 |
| 105001 | lateral x | 0.2 mm/s | *3.7 (11.2), 23 | 2.8 (2.0), 12 | 2.8 (2.0), 14 | 1.8 (9.8), 1.1 | 2.7 (2.4), 2.2 | 2.0 (9.3), 2.5 | *4.4 (11.2), 17 | 2.9 (2.0), 11 | 3.0 (2.0), 9.3 | 1.8 (9.8), 1.1 | 2.0 (9.3), 2.5 | 2.7 (2.4), 2.2 |
| 101406 | rotation | 1 deg/s | 4.3 (2.0), 33 | 2.4 (5.4), 14 | 5.9 (2.0), 27 | 6.6 (2.4), 3 | 2.0 (2.9), 1.9 | *4.2 (22.0), 3.2 | 5.6 (2.0), 26 | 5.8 (2.0), 19 | 2.1 (19.0), 10 | 6.6 (2.4), 3 | 4.1 (22.0), 3.2 | *2.1 (2.9), 1.9 |
| 105901 | rotation | 0.2 deg/s | 4.0 (39.1), 31 | 6.4 (39.1), 15 | 2.8 (44.9), 21 | 3.1 (2.4), 2.3 | 2.4 (3.9), 2.2 | *8.0 (39.1), 3.6 | 3.2 (39.1), 23 | 2.8 (44.9), 16 | 4.1 (39.1), 11 | 3.1 (2.4), 2.3 | 7.9 (39.1), 3.6 | *2.4 (3.9), 2.2 |
| 093513 | axial z | 1 mm/s | 2.2 (2.0), 17 | 1.6 (22.9), 7 | *2.9 (27.8), 13 | 3.8 (2.0), 1.2 | 3.7 (27.8), 2.1 | 2.0 (2.0), 1.6 | 2.3 (2.0), 13 | 2.7 (2.0), 9.9 | *1.7 (29.8), 5.2 | 3.8 (2.0), 1.2 | 2.0 (2.0), 1.6 | 3.7 (27.8), 2.1 |
| 104705 | axial z | 0.2 mm/s | 1.3 (29.8), 14 | 1.3 (30.3), 6.7 | *8.6 (2.4), 15 | 3.8 (9.8), 0.92 | 5.4 (2.0), 2.4 | 1.4 (29.3), 1.5 | 1.3 (19.0), 11 | 8.5 (2.4), 11 | *1.3 (42.0), 5.1 | 3.8 (9.8), 0.92 | 1.4 (29.3), 1.5 | 5.4 (2.0), 2.4 |
| 100826 | lateral y | 1 mm/s | 2.4 (2.0), 22 | *2.3 (4.9), 9.9 | 2.1 (2.0), 11 | 2.5 (2.0), 1 | 1.7 (37.6), 1.3 | 2.4 (2.0), 2.4 | 2.4 (2.0), 16 | *2.1 (2.0), 8.1 | 2.3 (8.8), 7.4 | 2.5 (2.0), 1 | 2.4 (2.0), 2.4 | 1.7 (37.6), 1.3 |
| 105420 | lateral y | 0.2 mm/s | 2.3 (13.2), 26 | *6.7 (2.9), 15 | 1.7 (2.9), 11 | 2.2 (2.9), 1.1 | 1.2 (30.8), 1.3 | 2.5 (13.2), 2.9 | 2.2 (13.2), 19 | *1.6 (2.9), 8.5 | 7.2 (2.9), 12 | 2.2 (2.9), 1.1 | 2.5 (13.2), 2.9 | 1.2 (30.8), 1.3 |

Largest line ratio inside 5–7 Hz over the 12 arm-log components (component):

| run | motion | speed | largest ratio in 5–7 Hz |
|---|---|---|---|
| 100244 | lateral x | 1 mm/s | 1.6 (tcp err z) |
| 105001 | lateral x | 0.2 mm/s | 1.7 (tcp err x) |
| 101406 | rotation | 1 deg/s | 4.1 (rot z) |
| 105901 | rotation | 0.2 deg/s | 1.0 (rot y) |
| 093513 | axial z | 1 mm/s | 1.6 (p z) |
| 104705 | axial z | 0.2 mm/s | 1.2 (tcp err z) |
| 100826 | lateral y | 1 mm/s | 1.7 (p x) |
| 105420 | lateral y | 0.2 mm/s | 1.7 (rot z) |

## Still holds (arm commanded still), last 10 s of each hold

Windows of 512 pulses (0.20 Hz bins). SD columns: median over holds of the robust SD of log10 distance within a hold, and of the SD of the logged swept coordinate within a hold.

| run | holds | windows | largest line ratio | at (Hz) | largest ratio in 5–7 Hz | SD of log10 distance | SD of logged coordinate | 1.5–5 Hz | 5–10 Hz | 10–20 Hz | 20–50 Hz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lateral x holds | home | 46 | 34.00 | 9.8 | 6.32 | 0.124 | 18 µm | 148.8 | 66.7 | 20.3 | 24.6 |
| lateral x holds | offset | 45 | 24.25 | 9.8 | 3.99 | 0.047 | 18 µm | 65.7 | 16.4 | 5.3 | 4.5 |
| rotation holds | home | 35 | 28.15 | 9.8 | 2.16 | 0.132 | 1.8 mdeg | 17.9 | 30.7 | 19.0 | 24.9 |
| rotation holds | offset | 31 | 9.45 | 9.8 | 0.96 | 0.039 | 1.8 mdeg | 77.6 | 17.5 | 8.4 | 3.5 |

## Reading

- Residual, 5–7 Hz: line ratio 6.2, 1.8, 1.9, 2.8 in the lateral x and rotation sweeps (100244, 105001, 101406, 105901), against 0.8, 0.5, 0.9, 1.4 in the controls. The band variance is 47, 3, 7, 15 times that of the speed-matched controls, and a 3-pulse running median leaves it unchanged, so it is not made by single high pulses.
- Arm log, 5–7 Hz: the largest line ratio of any component is 1.6, 1.7, 4.1, 1.0 in the lateral x and rotation sweeps and 1.6, 1.2, 1.7, 1.7 in the controls (the 4.1 of run 101406 is the swept rotation itself).
- Lines near 3 Hz and 9–10 Hz appear in the controls and in the still holds as well, so they are not specific to lateral x or rotation.
- The spectral bins are 0.78 Hz wide; the residual is in decades of normalized distance and is not converted to a phantom displacement.
