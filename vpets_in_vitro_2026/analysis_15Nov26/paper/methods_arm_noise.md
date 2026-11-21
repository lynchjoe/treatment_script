# Noise of the logged arm pose with the arm still

Standard deviation of the logged fiducial position (`arm_log/p_m`) per axis and of the logged
rotation vector (`arm_log/rotvec`) per component over the still (reference-phase) recording of
each run: `phases/reference` attribute `stream_result`, `t_first` to `t_last`, on
`arm_log/host_t` (10 s, 125 samples per second). Script: `derive_arm_noise.py` (prints this table;
raw files read-only). Axes are those of the element-table frame; the frame correction only changes
signs, so the values are the same in the logged frame.

| Run | File (in `exp1/15Nov26` or `exp3/15Nov26`) | Samples | x (µm) | y (µm) | z (µm) | rot x (m°) | rot y (m°) | rot z (m°) |
|---|---|---|---|---|---|---|---|---|
| Exp. 1 axial z sweep | `exp1_stair-axial-sweep-r1-d67e72ad_live_100hz_093513.h5` | 1250 | 18.0 | 8.4 | 12.1 | 1.11 | 1.54 | 1.86 |
| Exp. 1 lateral y sweep | `exp1_stair-lateral-y-sweep-r1-7a63b1e6_live_100hz_100826.h5` | 1251 | 18.0 | 8.6 | 12.4 | 1.10 | 1.63 | 1.84 |
| Exp. 1 lateral x holds | `exp1_stair-lateral-x-r1-e00679de_live_100hz_114739.h5` | 1250 | 17.2 | 8.3 | 11.8 | 1.07 | 1.56 | 1.76 |
| Exp. 1 rotation holds | `exp1_stair-rotation-r1-11d8c3e0_live_100hz_120058.h5` | 1250 | 17.7 | 8.7 | 12.0 | 1.03 | 1.61 | 1.80 |
| Exp. 3 run 1 | `exp3_cone-r1-aa8a4629_raw_100hz_144756.h5` | 1250 | 17.6 | 8.4 | 12.5 | 1.14 | 1.56 | 1.80 |
| Exp. 3 run 2 | `exp3_cone-r1-aa8a4629_raw_100hz_145013.h5` | 1250 | 17.9 | 8.7 | 12.2 | 1.10 | 1.67 | 1.84 |

Across the six runs: 17–18 µm (x), 8–9 µm (y), 12 µm (z); 1.0–1.1, 1.5–1.7 and 1.8–1.9
millidegrees (rotation-vector x, y, z). Root-sum-square position noise about 23 µm. This is the
noise of the logged pose (it includes the logger and the frame transform); it is not an independent
measurement of how still the phantom was.
