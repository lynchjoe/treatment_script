# Draft captions and caption notes: manuscript figures 1 to 5 and two additional figures

One section per figure: the draft caption, then notes with every number behind it and the numbers that differ from `report.md`. Figures are in `figures/` as PNG (600 dpi) and PDF.

## Figure 1: `exp1_resolution`

## Caption draft: `exp1_resolution`

**Fig. 1.** Response of the normalized Euclidean distance (Eq. 1 divided by the reference energy)
to small offsets of the phantom from home. All four panels: grey dots, individual pulses at their
logged offset; line, median; band, 25th–75th percentile; dashed line, the threshold τ₃ (τ_k =
μ_rest + k σ_rest) over all pulses of the 10 s still recording at the start of the same run;
vertical ticks, crossing of τ₃. (a) Axial z sweep
and (b) lateral y sweep through home (each 100 pulses/s, 1 mm/s, ±3 mm, 10 cycles = 20 passes
through home; only the central ±300 µm and ±900 µm are shown): the median and percentiles are taken
in bins of 16.7 µm (a) and 50 µm (b), and each tick is the median offset at which the Euclidean
distance first exceeds τ₃ for two consecutive pulses, walking outward from logged home, over the 20
half-passes on that side. (c) Lateral x and (d) rotation about axial z measured with still holds
(15 s holds, last 10 s used; every offset is reached from home and followed by a return to home; 3
visits per offset in random order; lateral x ±0.1 to ±0.4 mm, 49 holds; rotation ±0.1°, ±0.2°,
±0.3°, 37 holds): the dots are every 8th pulse of the last 10 s of each hold, at the offset or angle
logged at that pulse. The pulses of the three visits to one commanded offset are pooled into one
group, and those of all home holds into one group at zero (9 groups in (c), 7 in (d)); the line joins
the group medians, each placed at the median logged offset of its group, and the band joins their
25th and 75th percentiles, both interpolated linearly between groups. The ticks in (c) and (d) mark
where this interpolated median line crosses τ₃: −176 µm and +295 µm in (c), +0.16° in (d). No tick
is drawn on the − side of (d): the line crosses at −0.18°, but of the three −0.2° visits one is below
τ₃ and one is far above the other two (hold medians 0.075, 0.135, 0.71). The groups are 0.1 mm or
0.1° apart, so these crossings are located only to within the pair of groups on either side of them.
Offsets and angles are the logged arm pose relative to its mean during the still recording, in the
element-table frame. Lateral x and rotation are shown as holds because in their sweeps the Euclidean
distance does not return to the floor at logged home.

### Pooled hold groups and line crossings in (c), (d)

From `derive_exp1_resolution.py` (`group_holds`, `line_crossings`, `hold_crossings`); stored in
`derived/exp1_resolution.npz` as `<hold>_grp_*`, `<hold>_cross*`, `<hold>_pulse_*`. Pulses: last 10 s
of each hold; the figure shows every 8th (6106 of 48 846 in (c), 4608 of 36 858 in (d)); the group
statistics use all of them.

| Panel | Commanded level | Holds pooled | Pulses | Median logged offset | 25th / 50th / 75th percentile | Per-visit medians |
|---|---|---|---|---|---|---|
| (c) | −0.4 mm | 3 | 2991 | −427 µm | 0.220 / 0.257 / 0.292 | 0.212–0.294 |
| (c) | −0.3 mm | 3 | 2987 | −309 µm | 0.107 / 0.115 / 0.136 | 0.108–0.141 |
| (c) | −0.2 mm | 3 | 2997 | −203 µm | 0.106 / 0.120 / 0.138 | 0.109–0.139 |
| (c) | −0.1 mm | 3 | 2997 | −100 µm | 0.037 / 0.048 / 0.069 | 0.037–0.086 |
| (c) | home | 25 | 24 908 | −9 µm | 0.015 / 0.024 / 0.045 | 0.012–0.088 |
| (c) | +0.1 mm | 3 | 2987 | +126 µm | 0.028 / 0.036 / 0.042 | 0.025–0.042 |
| (c) | +0.2 mm | 3 | 2996 | +271 µm | 0.081 / 0.086 / 0.093 | 0.081–0.092 |
| (c) | +0.3 mm | 3 | 2999 | +332 µm | 0.102 / 0.109 / 0.132 | 0.100–0.135 |
| (c) | +0.4 mm | 3 | 2984 | +389 µm | 0.137 / 0.141 / 0.147 | 0.139–0.144 |
| (d) | −0.3° | 3 | 2984 | −0.296° | 0.151 / 0.157 / 0.164 | 0.148–0.160 |
| (d) | −0.2° | 3 | 2997 | −0.202° | 0.079 / 0.133 / 0.339 | 0.075, 0.135, 0.714 |
| (d) | −0.1° | 3 | 2983 | −0.104° | 0.026 / 0.029 / 0.033 | 0.027–0.030 |
| (d) | home | 19 | 18 916 | −0.001° | 0.013 / 0.017 / 0.023 | 0.013–0.032 |
| (d) | +0.1° | 3 | 2983 | +0.103° | 0.038 / 0.044 / 0.072 | 0.038–0.074 |
| (d) | +0.2° | 3 | 2995 | +0.198° | 0.116 / 0.131 / 0.182 | 0.111–0.187 |
| (d) | +0.3° | 3 | 3000 | +0.295° | 0.332 / 0.349 / 0.368 | 0.336–0.358 |

Crossing of the all-pulse τ₃ (0.094 in (c), 0.089 in (d)) by the interpolated median line. "Log" is
the interpolation on the logarithmic axis of the figure (where the drawn line meets the dashed line;
this is the value quoted and drawn); "linear" is the same on a linear axis. "One visit left out" is
the range of the log value when any one of the six visits of the two bracketing groups is dropped.

| Panel, side | Log | Linear | Bracketing groups (logged) | Crossings of τ₃ on that side | Inner visits under / outer visits over τ₃ | One visit left out | Tick |
|---|---|---|---|---|---|---|---|
| (c) − | 176 µm | 166 µm | −100 and −203 µm | 1 | 3 of 3 / 3 of 3 | 169–185 µm | drawn |
| (c) + | 295 µm | 294 µm | +271 and +332 µm | 1 | 3 of 3 / 3 of 3 | 282–304 µm | drawn |
| (d) − | 0.176° | 0.160° | −0.104 and −0.202° | 1 | 3 of 3 / 2 of 3 | 0.167–0.196° | not drawn |
| (d) + | 0.164° | 0.152° | +0.103 and +0.198° | 1 | 3 of 3 / 3 of 3 | 0.140–0.170° | drawn |

Rule for drawing a tick (in the derive script): the line crosses τ₃ once on that side; every visit
of the group just inside has its own median under τ₃ and every visit of the group just outside over
it; the two sides differ by less than a factor 2. Notes:

- The choice of axis matters little in (c) (2 to 10 µm) and by about 0.012–0.016° in (d); both are
  far smaller than the spacing of the groups.
- (c): the two sides differ by a factor 1.7 (176 against 295 µm). Each side is consistent across its
  visits, but on the + side the group just inside the crossing (+0.2 mm, median 0.086) is only 9 %
  under τ₃ (0.094), so the + crossing is sensitive to the threshold: it lies anywhere between the
  +271 and +332 µm groups. The commanded ±0.2 mm holds were logged at −203 and +271 µm.
- (d), − side: not clean. The pooled −0.2° median (0.133) is the middle one of three visits that
  read 0.075 (under τ₃), 0.135 and 0.714; the 25th–75th band of that group spans 0.079–0.339.
- A crossing between two groups is an interpolation, not a measurement: the holds support
  "between 0.1 and 0.2 mm" (− side) and "between 0.2 and 0.3 mm as commanded, 271–332 µm as logged"
  (+ side) for lateral x, and "between 0.1° and 0.2°" for rotation.
- The horizontal spread of the dots in (c) includes the arm log's own noise in x (SD about 18 µm
  within a hold) and the different rest positions of the home holds (−72 to +81 µm).

### Numbers for the caption / text

Thresholds (normalized Euclidean distance), from each run's own still recording:

| Panel | Run | Rest, all pulses (mean ± SD) | Rest, artifact pulses excluded | τ₃, all rest pulses | τ₃, artifact pulses excluded |
|---|---|---|---|---|---|
| (a) | axial z sweep, 100 pulses/s, 1 mm/s, ±3 mm | 0.0173 ± 0.0249 | 0.0110 ± 0.0032 | 0.092 | 0.021 |
| (b) | lateral y sweep, 100 pulses/s, 1 mm/s, ±3 mm | 0.0176 ± 0.0257 | 0.0113 ± 0.0034 | 0.095 | 0.022 |
| (c) | lateral x holds, 100 pulses/s | 0.0179 ± 0.0255 | 0.0116 ± 0.0033 | 0.094 | 0.022 |
| (d) | rotation holds (about axial z), 100 pulses/s | 0.0169 ± 0.0239 | 0.0110 ± 0.0031 | 0.089 | 0.020 |

Crossings of the shown sweeps, median [25th, 75th percentile] over half-passes, element-table frame:

| Panel | Threshold | − side | + side | Half-passes with a crossing (−, +) |
|---|---|---|---|---|
| (a) axial z | τ₃, all rest pulses | 63 [52, 72] µm | 55 [50, 74] µm | 20 of 20, 20 of 20 |
| (a) axial z | τ₃, artifact pulses excluded | 23 [16, 31] µm | 24 [12, 43] µm | 17 of 20, 16 of 20 |
| (b) lateral y | τ₃, all rest pulses | 319 [295, 329] µm | 307 [301, 321] µm | 20 of 20, 20 of 20 |
| (b) lateral y | τ₃, artifact pulses excluded | 62 [49, 92] µm | 47 [39, 72] µm | 19 of 20, 18 of 20 |

(The remaining half-passes were already over the threshold at the pulse nearest logged home and are
left out of the median.)

Ranges of the per-side medians over ALL sweep runs (`../exp1_resolution_table.csv`, 17 runs: 5
axial, 4 lateral y, 4 lateral x, 4 rotation; 10 and 100 pulses/s; 0.2, 1 and 5 mm/s or 0.2, 1 and
2 °/s):

| Motion | τ₃, all rest pulses | τ₃, artifact pulses excluded |
|---|---|---|
| Axial z | 49–72 µm | 10–33 µm |
| Lateral y | 260–331 µm (266–331 µm at 1 mm/s) | 11–97 µm (47–97 µm at 1 mm/s; 11–15 µm at 0.2 mm/s) |
| Lateral x | 70–202 µm | 16–89 µm, from under half of the half-passes |
| Rotation | 0.009–0.19°, inconsistent between runs | 0.004–0.038°, 0 to 5 of 20 half-passes per side: not usable |

Holds (medians of the normalized Euclidean distance per hold):

| Panel | Level (element frame) | Logged offset | Hold medians | Over τ₃ all / artifact pulses excluded |
|---|---|---|---|---|
| (c) | home (25 holds) | −72 to +81 µm | 0.012–0.088 | 0 / 13 of 25 |
| (c) | −0.1 mm | −79 to −116 µm | 0.037–0.086 | 0 / 3 of 3 |
| (c) | +0.1 mm | +76 to +146 µm | 0.025–0.042 | 0 / 3 |
| (c) | −0.2 mm | −199 to −210 µm | 0.109–0.139 | 3 / 3 |
| (c) | +0.2 mm | +240 to +284 µm | 0.081–0.092 | 0 / 3 |
| (c) | −0.3 mm | −304 to −312 µm | 0.108–0.141 | 3 / 3 |
| (c) | +0.3 mm | +316 to +342 µm | 0.100–0.135 | 3 / 3 |
| (c) | −0.4 mm | −416 to −448 µm | 0.21–0.29 | 3 / 3 |
| (c) | +0.4 mm | +373 to +399 µm | 0.139–0.144 | 3 / 3 |
| (d) | home (19 holds) | −0.005 to +0.005° | 0.013–0.032 | 0 / 4 of 19 |
| (d) | −0.1° | −0.103 to −0.105° | 0.027–0.030 | 0 / 3 |
| (d) | +0.1° | +0.092 to +0.104° | 0.038–0.074 | 0 / 3 |
| (d) | −0.2° | −0.202 to −0.203° | 0.075, 0.135, 0.71 | 2 / 3 |
| (d) | +0.2° | +0.195 to +0.202° | 0.111–0.187 | 3 / 3 |
| (d) | −0.3° | −0.293 to −0.299° | 0.148–0.160 | 3 / 3 |
| (d) | +0.3° | +0.294 to +0.296° | 0.336–0.358 | 3 / 3 |

Hold protocol: 15 s planned hold, last 10 s used (936–1000 pulses per hold), 3 visits per offset in
random order, each offset reached from home and followed by a return to home.

### Numbers that differ from report.md

No measured value changed; the frame correction changes signs and side labels only.

| Item | report.md / `exp1_resolution_table` | Here | Why |
|---|---|---|---|
| Lateral y, shown run, threshold (a), "+ side" | 319 [295, 329] µm | this is the − side | frame correction (lateral axes negated) swaps the sides |
| Lateral y, shown run, threshold (a), "− side" | 307 [301, 321] µm | this is the + side | same |
| Lateral y, shown run, threshold (b), "+ / − side" | 62 [49, 92] / 47 [39, 72] µm | − side 62, + side 47 | same |
| Lateral x hold offsets | logged +0.1 … +0.4 mm | −0.1 … −0.4 mm (and the reverse) | same; e.g. the holds that exceed threshold (a) already at 0.2 mm are on the − side here, + side in `holds.csv` |
| Rotation hold angles | sign as logged | unchanged | the rotation axis in `trajectory_meta` is (0, 0, 1), axial z, which the correction does not touch |
| Axial z | as logged | unchanged | z is not negated |
| Hold spread | MAD-based width (`holds.csv`, `l2_width`) | 25th–75th percentile | computed here from the same pulses; medians identical (asserted in the derive script) |
| Headline threshold | (b), artifact pulses excluded, in `exp1_report.py` | (a), all rest pulses | choice for the manuscript; both drawn |
| Lateral y range, threshold (a) | "266–331 µm" (the 1 mm/s runs) | 260–331 µm over all runs | the 0.2 mm/s run (260, 270 µm) is included in the all-run range |
| Lateral y range, threshold (b) | "47–97 µm" (1 mm/s) | 11–97 µm over all runs | same; report.md gives the slow run separately (11–15 µm) |
| Rotation range, threshold (b) | "not usable" | 0.004–0.038° listed, still not usable | listed for completeness only |

### Addition: numbers at τ₅ and τ₁₀ (no figure change)

### Figure 1 (`exp1_resolution`): additional numbers at τ₅ and τ₁₀

Nothing in this block is drawn: the figure shows only τ₃ over all rest pulses (dashed line and
crossing ticks). This block only adds the numbers needed to quote experiment 1 at the τ₁₀ threshold used in
experiment 2. Source: `derive_exp1_crossings.py` -> `derived/exp1_crossings_all_runs.csv`,
`derived/exp1_crossings_holds.csv`, `exp1_crossings_table.md` (every run, every side).

Rule, identical to the one behind Figure 1: threshold = μ_rest + k σ_rest over ALL quiet pulses of
the same run; each pass split at the logged zero crossing; walking outward from home, the first
point where two consecutive pulses are over threshold, linearly interpolated; median over the 20
half-passes on each side of home. Sides are in the element-table frame. The τ₃ rows reproduce
`../exp1_resolution_table.csv` exactly.

#### Numbers at τ₅ and τ₁₀

##### Thresholds (normalized Euclidean distance) of the four runs shown in Figure 1

| Panel | Run | τ₃ | τ₅ | τ₁₀ | τ₃, artifact pulses excluded |
|---|---|---|---|---|---|
| (a) axial z sweep | 093513 | 0.092 | 0.142 | 0.267 | 0.021 |
| (b) lateral y sweep | 100826 | 0.095 | 0.146 | 0.274 | 0.022 |
| (c) lateral x holds | 114739 | 0.094 | 0.145 | 0.273 | 0.022 |
| (d) rotation holds | 120058 | 0.089 | 0.137 | 0.256 | 0.020 |

Over the 17 sweep runs the τ₁₀ threshold is 0.22–0.31, the τ₅ threshold 0.12–0.17.

##### Crossings of the two sweeps shown in Figure 1, median [25th, 75th percentile]

| Panel | Threshold | − side | + side | Half-passes with a crossing (−, +) |
|---|---|---|---|---|
| (a) axial z | τ₃ | 63 [52, 72] µm | 55 [50, 74] µm | 20 of 20, 20 of 20 |
| (a) axial z | τ₅ | 80 [71, 84] µm | 73 [63, 91] µm | 20 of 20, 20 of 20 |
| (a) axial z | τ₁₀ | 105 [87, 116] µm | 110 [94, 118] µm | 20 of 20, 20 of 20 |
| (b) lateral y | τ₃ | 319 [295, 329] µm | 307 [301, 321] µm | 20 of 20, 20 of 20 |
| (b) lateral y | τ₅ | 425 [411, 435] µm | 419 [400, 442] µm | 20 of 20, 20 of 20 |
| (b) lateral y | τ₁₀ | 603 [595, 614] µm | 629 [610, 639] µm | 20 of 20, 20 of 20 |

The τ₁₀ crossing of (b), about 600–630 µm, lies inside the ±900 µm shown in Figure 1 (b); the
τ₁₀ line itself is not drawn there.

##### Numbers for the text: axial z and lateral y, range of the per-side medians

"100 Hz, 1 mm/s" is the two runs per motion at 100 pulses/s and 1 mm/s with ±3 mm extent: axial z
093513 and 095704; lateral y 094058 and 100826 (4 per-side medians each). "All runs" is every sweep
of that motion: axial z 5 runs (adds 092106 at 5 mm/s, 095957 at 10 pulses/s, 104705 at 0.2 mm/s,
±0.5 mm), lateral y 4 runs (adds 101118 at 10 pulses/s, 105420 at 0.2 mm/s, ±1 mm).

| Motion | Threshold | 100 Hz, 1 mm/s | All runs |
|---|---|---|---|
| Axial z | τ₃ | 54–65 µm | 49–72 µm |
| Axial z | τ₅ | 70–80 µm | 68–85 µm |
| Axial z | τ₁₀ | 101–110 µm | 82–122 µm |
| Lateral y | τ₃ | 279–319 µm | 260–331 µm |
| Lateral y | τ₅ | 396–425 µm | 385–425 µm |
| Lateral y | τ₁₀ | 557–629 µm | 557–666 µm |

At τ₁₀ every half-pass of every axial z and lateral y run has a crossing (200 of 200 and 160 of
160): none starts over threshold at home and none fails to cross. At τ₅, 6 of 200 axial
half-passes start over threshold (5 of them in the 10 pulses/s run); at τ₃, 18 of 200. Lateral y
has none at any of the three.

Search range and sweep extent: crossings are searched within 1.5 mm of home, or the sweep extent
where smaller. The largest single τ₁₀ crossing is 148 µm (axial z; smallest extent ±0.5 mm) and
679 µm (lateral y; smallest extent ±1 mm), so all τ₁₀ crossings are inside both limits and nothing
is extrapolated.

Candidate sentence: "At the τ₁₀ threshold used in experiment 2, the Euclidean distance crossed threshold at
101–110 µm axially and 557–629 µm in lateral y (medians per side of home, 100 pulses/s, 1 mm/s;
82–122 µm and 557–666 µm over all sweep runs), against 54–65 µm and 279–319 µm at τ₃."

##### Lateral x and rotation: still holds against the τ₁₀ line

Hold value: median over the last 10 s of a 15 s hold; 3 visits per offset level.

Lateral x (run 114739, τ₁₀ = 0.273, τ₅ = 0.145, τ₃ = 0.094):

| Level | Hold medians | Over τ₁₀ | Over τ₅ | Over τ₃ |
|---|---|---|---|---|
| home (25 holds) | 0.012–0.088 | 0 | 0 | 0 |
| −0.1 mm / +0.1 mm | 0.037–0.086 / 0.025–0.042 | 0 / 0 | 0 / 0 | 0 / 0 |
| −0.2 mm / +0.2 mm | 0.109–0.139 / 0.081–0.092 | 0 / 0 | 0 / 0 | 3 / 0 |
| −0.3 mm / +0.3 mm | 0.108–0.141 / 0.100–0.135 | 0 / 0 | 0 / 0 | 3 / 3 |
| −0.4 mm / +0.4 mm | 0.212–0.294 / 0.139–0.144 | 1 / 0 | 3 / 0 | 3 / 3 |

Plain statement: the lateral x holds do not reach τ₁₀ within the ±0.4 mm tested. One hold of 24
offset holds is over it (one of the three −0.4 mm visits, 0.294 against 0.273); the +0.4 mm holds sit
at about half the τ₁₀ line. The τ₁₀ displacement in lateral x is therefore above 0.4 mm on the
+ side and at about 0.4 mm or above on the − side; the holds give a lower bound, not a value.

Rotation about axial z (run 120058, τ₁₀ = 0.256, τ₅ = 0.137, τ₃ = 0.089):

| Level | Hold medians | Over τ₁₀ | Over τ₅ | Over τ₃ |
|---|---|---|---|---|
| home (19 holds) | 0.013–0.032 | 0 | 0 | 0 |
| −0.1° / +0.1° | 0.027–0.030 / 0.038–0.074 | 0 / 0 | 0 / 0 | 0 / 0 |
| −0.2° / +0.2° | 0.075, 0.135, 0.714 / 0.111–0.187 | 1 / 0 | 1 / 1 | 2 / 3 |
| −0.3° / +0.3° | 0.148–0.160 / 0.336–0.358 | 0 / 3 | 3 / 3 | 3 / 3 |

Plain statement: at τ₁₀ the rotation holds are one-sided. All three +0.3° holds are over the line;
none of the three −0.3° holds is (0.148–0.160, about 0.6 of the line). The single −0.2° hold over
τ₁₀ (0.714) is an isolated visit: the other two visits to the same angle read 0.075 and 0.135. So
the largest angle tested, 0.3°, exceeds τ₁₀ in one direction only, and "0.3°" cannot be quoted as
the τ₁₀ rotation without that qualification.

##### Lateral x and rotation sweeps at τ₁₀: does the per-pass rule give usable numbers?

Half-passes over the four sweep runs of each motion (160 per motion):

| Motion | Threshold | With a crossing | Over threshold at home (both nearest pulses) | Nearest pulse over | Never cross | Per-side medians |
|---|---|---|---|---|---|---|
| Lateral x | τ₃ | 123 | 37 | 52 | 0 | 70–202 µm |
| Lateral x | τ₅ | 133 | 27 | 41 | 0 | 88–276 µm |
| Lateral x | τ₁₀ | 156 | 4 | 13 | 0 | 184–598 µm |
| Rotation | τ₃ | 80 | 80 | 106 | 0 | 0.009–0.185° |
| Rotation | τ₅ | 103 | 57 | 82 | 0 | 0.012–0.216° |
| Rotation | τ₁₀ | 139 | 21 | 46 | 0 | 0.019–0.381° |

Lateral x: at τ₁₀ almost every half-pass has a floor to leave (4 of 160 start over threshold), so
the rule runs, but the result is not a usable single number. The per-side medians span 184–598 µm
over the four runs (184–383 µm in the two 100 Hz, 1 mm/s runs) and the quartiles within one side
are as wide as 77–393 µm and 110–504 µm. The largest single crossing is 767 µm, inside the smallest
extent (±1 mm).

Rotation: not usable at τ₁₀ either. 21 of 160 half-passes still start over threshold (14 of them
in run 101406, 1 °/s, whose + side gives 0.019° from 11 half-passes), and the per-side medians span
0.019–0.381°, a factor of 20 between runs. The largest single crossing, 0.484°, is inside the search
range; in the ±0.5° run the largest is 0.453°, close to its extent.

For both motions the holds remain the evidence to quote, with the limits stated above.

## Figure 2: `exp2_home`

## Caption draft: `exp2_home`

**Fig. X.** Detection of the home position between simulated breaths. The home reference is the
medoid of the motion-phase pulses of run A, found without the arm log (it lies 0.04 mm from logged
home), and is tested on run B (15 breaths, 6480 pulses at 100 Hz). The floor is the normalized
distance of run A's still recording (1000 pulses) to that reference, μ_rest = 0.032 and
σ_rest = 0.028; about 6 % of these rest pulses are one-sample timing-slip pulses (normalized
distance about 0.12 instead of about 0.03) and are included. Thresholds are μ_rest + kσ_rest:
0.115 at 3 SD and 0.307 at 10 SD. (a) Logged 3-D displacement of the phantom from home (top) and
normalized distance (bottom) over breaths 6 to 10 of the 15 of run B, with the rests before, between
and after them; time is measured from the start of the stretch shown. Shading marks the pulses
called home (distance under the 10 SD threshold, dashed). In the last rest shown the distance
oscillates at about 6 Hz; this occurs in 2 of the 16 rests, each following a breath during which
the arm's setpoint stream stalled, and is not present in the logged arm position. (b) Normalized distance against logged distance from home for every pulse of
run B's motion phase, with the 3 SD (dotted) and 10 SD (dashed) thresholds; the vertical line is at
0.5 mm. At 10 SD, 97.4 % of the pulses logged within 0.10 mm of home are under threshold, all 16
rests are detected (more than half of the rest's pulses under threshold), and the farthest pulse
called home is 0.50 mm from home; at 3 SD these are 84.0 %, 15 of 16 rests (94 %), and 0.40 mm.
With the roles reversed (reference from run B, 0.08 mm from logged home; tested on run A),
μ_rest = 0.034, σ_rest = 0.027, the thresholds are 0.116 (3 SD) and 0.307 (10 SD), and the
results are 97.4 %, 16 of 16 rests, 0.32 mm at 10 SD and 78.3 %, 15 of 16 rests, 0.27 mm at 3 SD.

### All caption statistics (from `derived/exp2_home.npz`)

| Direction | μ_rest | σ_rest | k (SD) | Threshold | At-home pulses under | Rests detected (of 16) | Farthest called home (mm) |
|---|---|---|---|---|---|---|---|
| A → B | 0.0322 | 0.0275 | 3  | 0.1147 | 84.0 % | 93.75 % | 0.396 |
| A → B |        |        | 5  | 0.1698 | 91.8 % | 93.75 % | 0.464 |
| A → B |        |        | 10 | 0.3073 | 97.4 % | 100 %   | 0.504 |
| A → B |        |        | 20 | 0.5825 | 99.4 % | 100 %   | 0.504 |
| B → A | 0.0338 | 0.0273 | 3  | 0.1157 | 78.3 % | 93.75 % | 0.274 |
| B → A |        |        | 5  | 0.1704 | 88.4 % | 100 %   | 0.304 |
| B → A |        |        | 10 | 0.3069 | 97.4 % | 100 %   | 0.317 |
| B → A |        |        | 20 | 0.5799 | 99.6 % | 100 %   | 0.355 |

"At home" is a logged distance under 0.10 mm. "Rests detected" is `rests_half` of
`resp_vpets_study.home_study` (more than half of a rest's pulses under threshold); with the looser
"any pulse under threshold" every rest is detected at every k.

### How the stretch in (a) was chosen

Breaths 6 to 10 of 15, with the six complete rests around them (21.2 to 44.8 s of the motion
phase). It is the five-breath stretch that best matches the whole run: 98.6 % (10 SD) and 84.5 %
(3 SD) of its at-home pulses are under threshold, against 97.4 % and 84.0 % for the whole run, and
one of its six rests oscillates, against two of sixteen in the run. Breaths 5 to 9 would look
cleaner (99.8 % / 90.8 %, no oscillating rest); breaths 7 to 11 would look worse (96.2 % / 79.6 %,
one oscillating rest and the start of the second).

### The oscillation in the last rest shown (from about 21.6 s on the figure's time axis)

Numbers from `check_exp2_home_rests.py` (reads the derived table and run B's arm log).

- **What it is in the VPETS trace.** A smooth oscillation of the normalized distance between about
  0.01 and 0.3 at 6.1 Hz, lasting the whole rest. It is not the timing-slip artefact (those are
  single pulses at about 0.12).
- **How common.** 2 of the 16 rests of run B: rest 11 (42.9 to 44.7 s, the one shown) and rest 12
  (47.3 to 49.3 s). In those two, 6.7 % and 32.9 % of at-home pulses are over the 10 SD threshold
  and 45 % and 71 % over 3 SD; in the other fourteen the figures are 0 to 7.0 % (median 0.5 %) and
  5 to 28 % (median 9 %). The 5 to 7 Hz RMS of log10(distance) is 0.35 and 0.30 in rests 11 and 12
  and 0.02 to 0.15 in the others. Without rests 11 and 12 the whole-run at-home fractions would be
  98.9 % (10 SD) and 88.7 % (3 SD).
- **Not in the arm log.** The logged position in the 5 to 7 Hz band during rest 11 is 4.3, 1.5,
  2.3 µm RMS (x, y, z) and the rotation vector 5 to 8 µrad, the same as in the still recording
  (3.2, 1.5, 1.7 µm; 3 to 6 µrad) and in the quiet rests. From panel (b), a distance of 0.3 needs
  roughly 0.15 to 0.2 mm of motion, about 40 times what the log shows at that frequency.
- **Relation to the stalled setpoint stream.** The logged path runs 0.10 s behind the plan for
  breaths 1 to 4, then falls further behind in steps: 0.17 s (breath 5), 0.39, 0.48 to 0.49
  (breaths 7 to 9), 0.69 s by the fall of breath 10, 0.88 (breaths 12, 13), 0.95 s (breaths 14,
  15). So the oscillation does not start where the arm first falls behind (breath 5). Each step
  coincides with gaps in the arm log's host clock (up to 195 ms). Most gaps fell during a rest
  (at 18.1, 21.6, 21.8, 26.5, 26.7, 56.9 s) and the rests after them are quiet. Only two groups
  fell while the arm was moving: 41.0 to 41.6 s (rising part of breath 10, 7 to 16 mm from home)
  and 46.2 to 46.6 s (falling part of breath 11, 11 to 5 mm). Rests 11 and 12 are exactly the rests
  that follow those two breaths.
- **Conclusion.** Not arm settling as the arm reports it, and not the gradual lateness itself. The
  evidence points to the phantom (or its mount, or the water) ringing at about 6 Hz after the arm
  was jerked by a stall in mid-breath, a motion the arm encoders do not see. This is an inference
  from timing; nothing in the recording measures the phantom independently, so the cause is
  strictly unconfirmed. It is a property of this run's arm control, not of the sensor, and it is
  left in the figure and in every statistic.

### Numbers that differ from report.md

- Floor: the report gives one value for both directions, 0.032 ± 0.028. That is the A → B floor;
  B → A is 0.034 ± 0.027.
- Medoid distance from logged home: the report says 0.04–0.07 mm; the table gives 0.036 and
  0.077 mm (0.04–0.08 mm).
- Everything else in the report's home table (thresholds 0.12 / 0.17 / 0.31 / 0.58, at-home
  fractions, rests detected, farthest pulse called home) matches after rounding.

## Figure 3: `method_comparison`

## Caption draft: `method_comparison`

**Fig. X.** Positions on the breathing loop found by three motion-sensing methods against their
false-positive rate (experiment 2, simulated respiration). Loop positions (of 32) found on more
than 90 % of breaths, against the false-positive rate of the worst position (share of pulses or
images elsewhere on the loop that match a position's reference), one line per method through its
thresholds k = 3, 5, 10, 20 (labels). The threshold of each method is k times that method's own
rest standard deviation (VPETS: rest pulses of the Euclidean distance; interface tracker: the tracked
displacement over rest frames; speckle tracker: its RMS short-term wander at rest; exact
definitions in the supplement), so equal k is not an equal operating point across methods; this
plot is what makes them comparable. Interface tracker (Thomas et al. 2021): filled, solid =
interface threshold T = 0.5; hollow, dashed = T = 0.25. Counts are the mean of the two reference /
test splits; the false-positive rate is the larger of the two.

Figure layout: single column (3.5 x 3.0 in), one panel, no panel letter. The former panels (a)
(logged displacement at detection) and (b) (delay after departure) are no longer drawn; their rows
stay in `derived/method_comparison.npz` and in the table below, for the text. Thresholds are
written as k for all three methods (first label "k = 3", then bare numbers); the same "k = 10"
notation is used in the figure `resp_timeseries`. The table's method name "Edge" is drawn as
"Interface". Legend entries: "VPETS", "Interface, T = 0.5", "Interface, T = 0.25", "Speckle".

### Loop positions found and false-positive rate (drawn)

Mean of the two splits (range in brackets), false-positive rate of the worst position. No rate is
zero, so none is clipped at the axis minimum. The two interface lines nearly coincide and their
k = 20 markers overlap. The speckle entries use the track re-zeroed 0.3 s before each departure, so
they follow the departure rule; the VPETS and interface entries do not depend on it.

| k | VPETS | Interface T = 0.5 | Interface T = 0.25 | Speckle 4 x 7 |
|---|---|---|---|---|
| 3 | 7 (7–7), 0.016 % | 7.5 (7–8), 47 % | 10.5 (10–11), 49 % | 1.5 (1–2), 0.09 % |
| 5 | 9 (9–9), 0.032 % | 11 (10–12), 53 % | 14.5 (13–16), 57 % | 4 (4–4), 0.19 % |
| 10 | 12.5 (12–13), 0.13 % | 21 (20–22), 63 % | 28.5 (25–32), 68 % | 7 (7–7), 9.7 % |
| 20 | 15 (14–16), 0.24 % | 32 (32–32), 71 % | 32 (32–32), 75 % | 8 (8–8), 27 % |

### Onset of a breath (not drawn; numbers for the text)

Time reference for all rows: the logged departure of a breath, the last time before the breath
that the logged 3-D displacement of the phantom from that rest's own median position rises through
0.05 mm (arm log, 125 samples/s; the rest runs from the previous breath's return under 0.3 mm to
this breath's rise over 0.3 mm, without its first 0.3 s). The distance is taken from the rest
position and not from home because the arm rested up to 0.12 mm from home between breaths; measured
from home, the departure was assigned to the previous breath's return on 7 of 30 array-run breaths,
an error in the reference event, not a choice of operating point. One breath (run A, breath 13)
keeps a departure 0.68 s before its rise under this rule too, because the arm oscillated by more
than 0.05 mm about its rest position during that rest; it is kept in the statistics. Breaths
detected before the departure ("early") are kept in the statistics as negative delays.

What the breaths are, per method. VPETS: 30 breaths, two array runs of 15 pooled, each run tested
against the home reference (blind medoid) of the other; detection = first 2 consecutive pulses over
rest mean + k rest standard deviations, searched from 0.3 s before the departure; pulse-to-arm
clock lag +5 ms. Speckle tracker (4 sub-apertures of 7 elements): the same 30 breaths and lag;
detection = first 2 consecutive pulses with the displacement relative to 0.3 s before the departure
over k times its rest wander. Interface tracker: 28 breaths of one filmed arm-only run; detection =
first video frame after the planned inhale start with |dz_i| > k times its rest standard deviation
(>= 1 mm for the gate); video placed on the arm clock by the "shape" alignment; T = 0.5 has a rest
standard deviation of 0.037 mm, T = 0.25 of 0.043 mm. The interface displacement dz_i is measured
from its mean over the rest frames, the same "rest mean + k" rule as the other methods. The k = 10
interface rows (0.372 mm at T = 0.5, 0.425 mm at T = 0.25) were added so that all three methods
have a row at the k of the VPETS respiration threshold.

Median (25th–75th percentile) over breaths; early / detected breaths. Every breath is detected in
every row (30 of 30, 28 of 28): no interface row has a breath without a detection. The last column
gives the displacement at detection measured from the rest position instead of from home.

| Row | Displacement from home (mm) | Delay (ms) | Early | Displacement from rest position (mm) |
|---|---|---|---|---|
| VPETS k = 3 | 0.076 (0.050–0.098) | +15 (−135 to +40) | 13 / 30 | 0.078 (0.028–0.093) |
| VPETS k = 5 | 0.088 (0.067–0.105) | +35 (+20 to +60) | 6 / 30 | 0.092 (0.076–0.100) |
| VPETS k = 10 | 0.125 (0.104–0.140) | +90 (+60 to +108) | 2 / 30 | 0.121 (0.107–0.131) |
| Interface T = 0.5, k = 3 | 0.152 (0.140–0.173) | +135 (+117 to +146) | 0 / 28 | 0.157 (0.136–0.176) |
| Interface T = 0.5, k = 5 | 0.441 (0.341–0.609) | +272 (+239 to +301) | 0 / 28 | 0.405 (0.328–0.588) |
| Interface T = 0.5, k = 10 | 1.433 (1.304–1.614) | +408 (+389 to +437) | 0 / 28 | 1.413 (1.295–1.589) |
| Interface T = 0.5, 1 mm gate | 8.63 (8.31–9.01) | +786 (+769 to +806) | 0 / 28 | 8.61 (8.29–8.99) |
| Interface T = 0.25, k = 3 | 0.279 (0.223–0.370) | +229 (+202 to +268) | 0 / 28 | 0.264 (0.214–0.362) |
| Interface T = 0.25, k = 5 | 1.127 (1.021–1.234) | +375 (+353 to +390) | 0 / 28 | 1.096 (1.004–1.221) |
| Interface T = 0.25, k = 10 | 7.440 (7.052–7.920) | +747 (+718 to +765) | 0 / 28 | 7.430 (7.031–7.903) |
| Interface T = 0.25, 1 mm gate | 9.94 (9.63–10.13) | +839 (+809 to +865) | 0 / 28 | 9.93 (9.63–10.10) |
| Speckle k = 3 | 0.133 (0.108–0.158) | +115 (+60 to +137) | 1 / 30 | 0.134 (0.112–0.156) |
| Speckle k = 5 | 0.332 (0.216–0.457) | +245 (+165 to +287) | 0 / 30 | 0.340 (0.209–0.458) |
| Speckle k = 10 | 1.070 (0.705–1.188) | +370 (+307 to +400) | 0 / 30 | 1.109 (0.736–1.176) |

VPETS and speckle delays are multiples of the 10 ms pulse period (medians over an even number of
breaths can end in 5).

The interface k = 10 rows are sensitive to the level. At the start of every breath the interface
first moves about +0.45 mm (range of the lobe's peak over the 28 breaths 0.39 to 0.49 mm, that is
10.6 to 13.3 rest standard deviations at T = 0.5) before the main axial excursion of opposite sign.
At T = 0.5 the k = 10 level (0.372 mm) lies just under that peak, so all 28 detections are on this
first lobe (+408 ms); a level of k = 12 already misses the lobe on part of the breaths (+476 ms,
75th percentile +721 ms) and k = 13 on most (+714 ms). At T = 0.25 the k = 10 level (0.425 mm) is
not reached on the first lobe and the detection waits for the main excursion (+747 ms, 7.4 mm from
home), close to the 1 mm gate. The k = 12 and k = 13 values are a one-off check on the stored
track, not rows of the table.

The displacement from home is kept as the tabulated quantity. It is not fully consistent with the
reference event, since a breath that starts 0.1 mm from home is already "0.1 mm displaced" before
it moves; the medians of the two measures agree within 0.04 mm in every row, and the largest
difference is the VPETS k = 3 lower quartile (0.050 mm from home, 0.028 mm from the rest position).

With run A breath 13 left out (the rows it touches; 29 breaths): VPETS k = 3 0.071 mm
(0.050–0.091), +20 ms (−120 to +40), 12 / 29 early; k = 5 0.089 mm (0.066–0.105), +30 ms
(+20 to +60), 6 / 29; k = 10 0.126 mm (0.105–0.141), +90 ms (+60 to +100), 2 / 29. Speckle k = 3
0.138 mm (0.110–0.160), +120 ms (+60 to +140), 1 / 29; k = 5 0.336 mm (0.213–0.457), +250 ms
(+180 to +290), 0 / 29; k = 10 1.070 mm (0.673–1.190), +370 ms (+300 to +400), 0 / 29. No median
moves by more than 5 ms (half a pulse period, the step between the medians of 30 and of 29 values)
or 0.005 mm, so the breath is kept. The interface rows do not contain it.

No rest frame (of 936) is over any interface level with this zero, for either T.

Notes on the interface zero (not for the caption proper). As published, dz_i is measured from the
first image; those rows are stored in the table under the variant names "T = 0.5, as published" and
"T = 0.25, as published" and are not drawn (the region study does not depend on the zero, so the
figure has no as-published version and `fig_method_comparison.py` no longer reads
`VPETS_PAPER_AS_PUBLISHED`). For T = 0.5 the zero changes nothing: the rest mean is +0.0014 mm, the
same frame is the detection in all 28 breaths under every criterion, and every T = 0.5 number above
is identical with either zero. For T = 0.25 the as-published track holds a standing offset of
+0.144 mm during the rests against a k = 3 level of 0.128 mm, so 588 of 936 rest frames are over
the level, 28 of 28 breaths are flagged before the departure (25 already over at the last frame
before the planned start), and the k = 3 row reads 0.038 mm (0.028–0.054) and −190 ms
(−197 to −178), which is not a detection of the breath. Its k = 5 row is partly affected
(0.112 mm (0.082–0.125), +98 ms (+45 to +107), 6 of 28 early, 59 rest frames over), its k = 10 row
reads 1.675 mm (1.517–1.806), +431 ms (+407 to +451) because the offset lifts the first lobe over
the level, and its 1 mm gate reads 10.52 mm (10.15–10.88), +872 ms (+838 to +885).

Alternative timing (medians; displacement, delay, early). VPETS at clock lag −15 / +25 ms:
k = 3 0.073 / 0.086 mm, −5 / +35 ms, 15 / 11 early; k = 5 0.076 / 0.100 mm, +15 / +55 ms, 7 / 6;
k = 10 0.093 / 0.140 mm, +70 / +110 ms, 1 / 2. Speckle at −15 / +25 ms: k = 3 0.107 / 0.168 mm,
+90 / +140 ms, 2 / 1; k = 5 0.281 / 0.493 mm, +230 / +280 ms, 0 / 0; k = 10 0.902 / 1.250 mm,
+355 / +395 ms, 0 / 0. Interface on the first-motion alignment (80 ms earlier): T = 0.5: k = 3
0.097 mm, +55 ms, 2 early; k = 5 0.213 mm, +192 ms; k = 10 0.817 mm, +328 ms; gate 6.61 mm,
+706 ms. T = 0.25: k = 3 0.189 mm, +149 ms; k = 5 0.597 mm, +295 ms; k = 10 5.602 mm, +667 ms; gate
7.77 mm, +759 ms (as published, first-motion: k = 3 0.028 mm, −184 ms, 28 early; k = 5 0.057 mm,
+19 ms, 12 early; k = 10 0.980 mm, +351 ms; gate 8.50 mm, +792 ms).

Departure rule, record of the change. `method_comparison_departure_check.md` (script
`check_method_comparison_departure.py`) lists the 7 breaths (run A: 8, 10, 11, 13; run B: 8, 10,
13; gap from departure to rise 0.58 to 2.02 s against a normal 0.24 s) and every row under the
earlier rule, the earlier rule without those breaths, and two candidate replacements (that record
predates the k = 10 interface rows and does not list them). Under the earlier rule the rows read:
VPETS 0.084 / 0.092 / 0.126 mm, 0 / +30 / +80 ms, 14 / 7 / 3 early; interface T = 0.5 +135 / +278 /
+420 / +796 ms (k = 3 / 5 / 10 / gate); interface T = 0.25 +234 / +386 / +755 / +856 ms; speckle
0.125 / 0.336 / 0.972 mm, +85 / +240 / +360 ms, 3 / 2 / 0 early. `VPETS_PAPER_OLD_DEPARTURE=1`
reproduces them (`derived/method_comparison_old_departure.npz`).

### Numbers that differ from report.md

| Quantity | report.md | Here | Why |
|---|---|---|---|
| Interface T = 0.5, k = 3 delay | 256–336 ms (table), "about 210–440 ms (3 to 5 SD)" in the summary | +55 ms (first-motion) to +135 ms (shape) | New time reference: logged departure instead of planned inhale start. The departure is a median 199 ms (188–231 ms) after the planned start in the filmed breaths. The report's "43 ms" is the FIRST exceedance of 0.05 mm from home after the planned start, which rest jitter of the arm triggers early; it is not the same event. |
| Interface T = 0.5, k = 5 delay | 402–482 ms | +192 to +272 ms | same |
| Interface T = 0.5, 1 mm gate delay | 910–990 ms | +706 to +786 ms | same |
| Interface displacement at detection (T = 0.5) | 0.10–0.15, 0.21–0.44, 6.6–8.6 mm | 0.097–0.152, 0.213–0.441, 6.61–8.63 mm | unchanged (same frames, same log) |
| Interface k = 10 (both T) | not in the report | see above | new rows |
| VPETS positions found at k = 3 | 6 | 7 (both directions) | `resp_vpets_output.txt` and `resp_vpets_regions.csv` both give 7; the report's 6 looks like a slip |
| VPETS positions found at k = 5 | 8–9 | 9 (both directions) | same source; both directions give 9 |
| VPETS false-positive rate, worst position, k = 20 | 0.2 % | 0.24 % | rounding only |
| VPETS k = 10 displacement, delay | 0.09–0.14 mm, 50–120 ms (range over runs and lags) | 0.125 mm, +90 ms pooled at +5 ms (0.093–0.140 mm, +70 to +110 ms over the lags) | departure from the rest position instead of from home (+10 ms on the median); pooled over both runs instead of per run |
| VPETS k = 3, k = 5 delay | about 0 ms; 0–80 ms | +15 ms (−5 to +35 over lags); +35 ms (+15 to +55) | departure rule; pooling |
| VPETS early breaths at k = 3 / 5 / 10 | 5–10, 3–5, 0–3 of 15 per run | 13, 6, 2 of 30 pooled at +5 ms | departure rule (the earlier rule gives 14, 7, 3 of 30) and pooling |
| Speckle 4 x 7 onset | 0.12 / 0.34 / 0.97 mm, 85 / 240 / 360 ms | 0.133 / 0.332 / 1.070 mm, +115 / +245 / +370 ms | departure rule: the departure moves on 23 of 30 breaths and with it the re-zero instant 0.3 s earlier (the earlier rule reproduces 0.125 / 0.336 / 0.972 mm, 85 / 240 / 360 ms) |
| Speckle 4 x 7 positions found, worst false-positive rate | 5: 4, 0.2 %; 10: 7, 11 %; 20: 8–9, 32 % | 3: 1.5, 0.09 %; 5: 4, 0.19 %; 10: 7, 9.7 %; 20: 8, 27 % | re-zero instant follows the departure rule (the earlier rule reproduces the columns of `speckle_compare.csv`); the k = 3 row is not tabulated in the report |
| Interface T = 0.25 (all rows) | not in the report | see above | new track |
| Interface zero | first image | mean over the rest frames | "rest mean + k" rule; no change at T = 0.5 (rest mean +0.0014 mm, identical detections) |

## Figure 4: `speckle_tradeoff`

## Caption draft: `speckle_tradeoff`

**Fig. X.** Latency and rest noise of sub-aperture speckle tracking for 25 layouts (3, 4, 6, 8 or
12 sub-apertures of 1, 3, 7, 13 or 19 elements) on the simulated-respiration runs.
**(a)** Modelled time per estimate against elements per sub-aperture, one line per number of
sub-apertures. **(b)** Rest noise against modelled time per estimate; colour = number of sub-apertures
as in (a), marker shape = elements per sub-aperture. Rest noise is the RMS over the still recording
of the change of the displacement estimate across 50 pulses, mean of the two runs.

Modelled time per estimate = acquisition + transfer + computation; it is a model assembled from one
modelled and two measured terms, not a measured end-to-end latency.
Acquisition (modelled): one transmit per sub-aperture, sequential, 200 µs each after Marquet et al.
2006 (0.6–2.4 ms). Transfer (measured rate applied to a byte count): RF bytes of one estimate
divided by the bulk readout rate of this system, 85.9 MB/s (mean of 85.0 and 86.7 MB/s, measured on
14 Nov 2026 as an after-loop readout of the whole array over 1000 iterations); this excludes any
per-request overhead of reading one pulse out as it is taken and assumes that a sub-aperture's
channels read out at the same aggregate rate as the full array, so it is a lower bound
(0.03–2.12 ms). Computation (measured): single-threaded numpy on the analysis computer
(0.09–0.21 ms).

The modelled time spans 0.72 ms (3 x 1) to 4.73 ms (12 x 19). Rest noise spans 0.026 mm to 0.067 mm (3 x 1),
except the 12 x 3 layout (hollow marker; 0.158 mm at 2.91 ms), an unexplained outlier. Totals
(acquisition + transfer + computation): 4 x 7, the layout used in the method comparison,
0.80 + 0.26 + 0.10 = 1.16 ms at 0.038 mm; the lowest-noise layouts, 8 x 3 and 12 x 13 (both
0.026 mm), 1.60 + 0.22 + 0.13 = 1.96 ms and 2.40 + 1.45 + 0.20 = 4.05 ms (next: 6 x 19 and 8 x 19,
0.027 mm, 2.40 and 3.18 ms); the largest layout, 12 x 19, 2.40 + 2.12 + 0.21 = 4.73 ms at
0.031 mm. All of these, and every layout, are under the 10 ms period of 100 Hz pulsing on these
terms. More sub-apertures lower the noise up to about 8 and cost 200 µs of acquisition each; more
elements per sub-aperture add transfer time without a consistent gain in noise.

### Numbers that differ from report.md

| Quantity | report.md | Here | Why |
|---|---|---|---|
| Transfer rate | 37 MB/s (planning figure) | 85.9 MB/s (measured, 14 Nov 2026) | measured bulk rate replaces the planning figure |
| Latency range, 25 layouts | 0.75–7.5 ms | 0.72–4.73 ms | transfer term 2.3 times smaller |
| 3 x 1 | 0.60 + 0.06 + 0.09 = 0.75 ms | 0.60 + 0.03 + 0.09 = 0.72 ms | same |
| 4 x 1 | 0.80 + 0.09 + 0.10 = 0.98 ms | 0.80 + 0.04 + 0.10 = 0.93 ms | same |
| 4 x 7 | 0.80 + 0.61 + 0.10 = 1.51 ms | 0.80 + 0.26 + 0.10 = 1.16 ms | same |
| 4 x 19 | 0.80 + 1.64 + 0.11 = 2.56 ms | 0.80 + 0.71 + 0.11 = 1.62 ms | same |
| 8 x 7 | 1.60 + 1.21 + 0.14 = 2.95 ms | 1.60 + 0.52 + 0.14 = 2.26 ms | same |
| 12 x 7 | 2.40 + 1.82 + 0.18 = 4.40 ms | 2.40 + 0.78 + 0.18 = 3.37 ms | same |
| 12 x 19 | 2.40 + 4.93 + 0.21 = 7.54 ms | 2.40 + 2.12 + 0.21 = 4.73 ms | same |
| "transfer-dominated for large sub-apertures" (summary) | transfer > acquisition for 13–19 elements | transfer stays below acquisition for every layout (largest ratio 2.12 / 2.40 at 12 x 19) | same |
| Rest noise, 12 x 3 outlier | 0.067–0.027 mm, 0.16 mm | 0.067–0.026 mm, 0.158 mm | unchanged (lowest is 0.0259 mm at 8 x 3 and 12 x 13; the report quotes 12 x 7, 0.027) |

The 37 MB/s values are kept in the derived table as `transfer_planning_ms` and `total_planning_ms`.

## Figure 5: `exp3_stationary_focus`

## Caption draft: `exp3_stationary_focus`

**Fig. 5.** Tilting the phantom about the focus. The phantom was pivoted about the fiducial at the
array focus: a 5 s spiral out to a 1° tilt, three 20 s revolutions of the tilt axis at 1°, and a
5 s spiral back (100 pulses/s). (a) Logged tilt. (b) Normalized distance to the medoid of the 10 s
still recording that preceded the motion; dashed line: 10 SD threshold, μ_rest + 10σ_rest = 0.272
(μ_rest = 0.0186, σ_rest = 0.0254 over the other 999 still pulses, timing-slip pulses included).
(c) Displacement magnitude: logged displacement of the fiducial from home (black) and the
displacement reported by sub-aperture speckle tracking (4 sub-apertures of 7 elements, track point
10 mm in front of the focus; green). (d)–(f) The same quantities during the first 2.4 s (grey band
in (a)–(c)). Vertical lines mark detection: VPETS (blue) at the first two consecutive pulses over
10 SD, 1.15 s after the start of the motion, at a logged tilt of 0.056° and a logged fiducial
displacement of 68 µm; speckle tracking (green) at the first two consecutive pulses over k = 5
(k times its rest noise of 0.041 mm, the RMS change of its output over 0.5 s at rest), at 1.54 s, 0.13° and
65 µm. During the held 1° tilt the normalized distance stays between 0.45 and 3.7 (median 1.6) and
repeats each revolution; the speckle tracker reports a median displacement of 1.5 mm (25th–75th
percentile 1.1–1.8 mm) while the logged fiducial displacement has a median of 0.09 mm (95th
percentile 0.17 mm). At the moment of VPETS detection the logged fiducial displacement (36–68 µm
in the two runs at 10 SD; 35–140 µm over thresholds and the clock uncertainty) is inside the
range of translation to which VPETS already responds (Fig. 1), so these runs do not isolate
sensitivity to motion away from the focus. Pulse times are placed on the arm clock with a lag of
+5 ms (uncertain by about ±20 ms); time is from the start of the motion trajectory.

Panel letters: six, (a)–(c) down the left column (whole run) and (d)–(f) down the right (onset).

### Numbers for this run (shown; file stamp 144756) and the repeat (145013)

VPETS reference = medoid of the still recording (pulse index 273 of 1000 in the shown run, 892 in
the repeat); floor over the other 999 still pulses.

| | Shown run | Repeat |
|---|---|---|
| μ_rest ± σ_rest (medoid reference) | 0.0186 ± 0.0254 | 0.0200 ± 0.0317 |
| 10 SD threshold | 0.272 | 0.337 |
| VPETS detection, 10 SD: tilt, logged fiducial displacement, time | 0.056°, 68 µm, 1.15 s | 0.065°, 36 µm, 1.24 s |
| Speckle 4 × 7 rest noise (k = 1) | 0.041 mm | 0.038 mm |
| Speckle detection, k = 3 | 0.068°, 66 µm, 1.23 s | 0.062°, 33 µm, 1.23 s |
| Speckle detection, k = 5 | 0.131°, 65 µm, 1.54 s | 0.105°, 67 µm, 1.46 s |
| Speckle detection, k = 10 | 0.196°, 136 µm, 1.83 s | 0.206°, 87 µm, 1.85 s |
| Held tilt (> 0.95°): normalized distance min / median / max | 0.45 / 1.63 / 3.69 | 0.44 / 1.68 / 3.73 |
| Held tilt: speckle-reported displacement, median [25th, 75th] | 1.50 [1.11, 1.77] mm | 1.51 [1.09, 1.75] mm |
| Held tilt: logged fiducial displacement, median / 95th percentile / maximum | 87 / 166 / 279 µm | 82 / 171 / 293 µm |
| Logged fiducial SD at rest, x / y / z | 18 / 8 / 12 µm | 18 / 9 / 12 µm |

### Detection tilt with the median reference and with the medoid reference

Logged tilt (°) and logged fiducial displacement (µm) at detection; lag +5 ms; "out" = first two
consecutive pulses over threshold, "return" = last such pulse. Median reference: per-sample median
of the still recording, floor over all 1000 still pulses (as `../onset_vpets.py`; the values
reproduce the +5 ms rows of `../onset_vpets_output.txt`). Medoid reference: as in the figure.

| Run | k (SD) | Threshold, median / medoid | Out, median ref. | Out, medoid ref. | Return, median ref. | Return, medoid ref. |
|---|---|---|---|---|---|---|
| 144756 | 3 | 0.093 / 0.095 | 0.011°, 78 µm | 0.011°, 78 µm | 0.007°, 34 µm | 0.007°, 34 µm |
| 144756 | 5 | 0.145 / 0.146 | 0.053°, 61 µm | 0.053°, 61 µm | 0.009°, 46 µm | 0.009°, 46 µm |
| 144756 | 10 | 0.274 / 0.272 | 0.056°, 68 µm | 0.056°, 68 µm | 0.026°, 92 µm | 0.026°, 92 µm |
| 145013 | 3 | 0.103 / 0.115 | 0.048°, 46 µm | 0.055°, 89 µm | 0.032°, 73 µm | 0.032°, 73 µm |
| 145013 | 5 | 0.160 / 0.179 | 0.054°, 80 µm | 0.054°, 80 µm | 0.058°, 78 µm | 0.058°, 78 µm |
| 145013 | 10 | 0.303 / 0.337 | 0.059°, 37 µm | 0.065°, 36 µm | 0.070°, 108 µm | 0.070°, 108 µm |

Floors: median reference 0.0157 ± 0.0258 (144756), 0.0168 ± 0.0286 (145013); medoid reference
0.0186 ± 0.0254, 0.0200 ± 0.0317. In the shown run the detections fall on the same pulses with
either reference. In the repeat the medoid raises the thresholds by about 11 % and moves two of
the three spiral-out detections later by 1 to 3 pulses; the returns are unchanged.

### Numbers that differ from report.md

| Item | report.md | Here | Why |
|---|---|---|---|
| VPETS reference | per-sample median of the still recording, floor in-sample over all still pulses | medoid still pulse, floor over the other still pulses | reference definition changed for the manuscript |
| 10 SD threshold | 0.274 (144756), 0.303 (145013) | 0.272, 0.337 | medoid reference |
| VPETS tilt at detection, 10 SD, spiral out | 0.05–0.06° (0.053–0.060° and 0.058–0.062° over the three clock lags) | 0.056° (shown run), 0.065° (repeat) at +5 ms | medoid reference moves the repeat from 0.059° to 0.065°; the repeat now rounds to 0.07°, so "0.05–0.06°" holds for the shown run and for 5 SD, not for the repeat at 10 SD |
| VPETS tilt at detection, 3 SD | 0.01–0.05° | 0.011° (shown), 0.055° (repeat) | medoid reference (repeat: 0.048° before) |
| Held-tilt normalized distance | "0.5–3.9" | 0.45–3.7 (shown), 0.44–3.7 (repeat) | medoid reference; median reference gives 0.45–3.75 and 0.44–3.77 |
| Logged fiducial during the held tilt | "moved under 0.1 mm" | median 0.09 mm, 95th percentile 0.17 mm, maximum 0.28–0.29 mm | computed here per pulse; the report's statement holds for the median, not for every pulse |
| Frame correction | not applied | applied (`to_element_frame`) | no numerical effect: only the magnitudes of the tilt and of the fiducial displacement are used |

## Additional figure (draft): `resp_timeseries`

### Figure: `resp_timeseries`

### Caption draft: `resp_timeseries`

**Fig. X.** Onset of a breath as seen by three motion-sensing methods during simulated
respiration, all thresholded at k = 10. Five consecutive breaths per panel; all panels span 23.6 s.
The threshold of each method (dashed) is k times that method's own rest standard deviation (VPETS:
rest pulses of the Euclidean distance; interface tracker: the tracked displacement over rest
frames; speckle tracker: its RMS short-term wander at rest; exact definitions in the supplement).
Thin grey vertical lines: logged departure of each breath, the last time before the breath that
the logged 3-D displacement from that rest's own median position rises through 0.05 mm (arm log,
125 samples per second). Triangles: the method's detection of that breath. Heading of each panel:
median delay of the detection after the logged departure (25th–75th percentile) over all breaths
of the full data set at k = 10 (VPETS and speckle tracker: 30 breaths, two array runs pooled;
interface tracker: 28 breaths of the filmed run).
**(a)** VPETS: Euclidean distance to the home reference (blind medoid of run A) over the reference
energy, one array run (run B, 100 pulses per second), breaths 6 to 10 of 15, the same stretch as
Fig. 2(a). Dashed: 0.307 (rest 0.032 ± 0.028, run A's still recording). Shading: pulses called
home (under the threshold). Black, right-hand axis: logged 3-D displacement magnitude of the same
pulses, the trace of (b), on the axis limits of (b) and (c). Delay 90 ms (60–108).
**(b)** Speckle tracker (4 sub-apertures of 7 elements), same pulses and time axis as (a):
magnitude of its displacement estimate and the logged 3-D displacement magnitude (black; peak 13.7
to 16.2 mm). The tracker sums steps and drifts, so its estimate is set to zero 0.3 s before the
logged departure of every breath (using the arm log); the trace drops to zero there, and the flat
steps of 0.8 to 2.6 mm between breaths are the accumulated error left by the previous breath.
Dashed: 0.390 mm (rest value 0.039 mm, run B's still recording). Delay 370 ms (307–400).
**(c)** Interface tracker (B-mode, interface threshold T = 0.5, about 13.5 new images per second)
on a separate, filmed arm-only run (breaths 17 to 21 of 30, its own time axis, not synchronized
with (a) and (b)): magnitude of the tracked interface displacement, measured from its mean over
the rest frames, and the logged 3-D displacement magnitude (black; peak 14.0 to 16.3 mm). The
tracker measures axial z only (peak 4.1 to 4.7 mm tracked against 4.0 to 4.7 mm logged), which is
why its trace sits below the black one. Dashed: 0.372 mm (rest standard deviation 0.037 mm). Delay
408 ms (389–437).
Detection rules: VPETS, first 2 consecutive pulses over the threshold, searched from 0.3 s before
the departure; speckle, first 2 consecutive pulses over the threshold from the re-zero instant;
interface, first image after the planned inhale start with the magnitude over the threshold.
Logged positions are in the element-table frame.

Figure layout: single column (3.5 x 5.4 in), three stacked panels. Former panels (a) (logged
displacement and components) and (d) (interface axial z) are dropped; former (b), (c), (e) are now
(a), (b), (c). One legend above (a) serves all panels ("Logged displacement", "Logged departure",
"k = 10", "Detection", "Called home"); each panel is headed by its method name in the method's
colour and "Delay <median> ms (<25th>–<75th>)". Panel (a) alone has a right-hand axis
("Displacement magnitude (mm)", logarithmic, 0.01 to 40 mm as in (b) and (c)) for the logged
displacement; all three panels keep one width (2.14 in), so the right margin is empty beside (b)
and (c), and the headings and the legend run over it to the figure's right edge. The separate run of (c) is marked in its x label
("Time (s), separate run"). Threshold notation: "k = 10" (not "SD" or "noise units"), the same
notation as the k labels of Fig. 3. The y label of (a) is `paper_style.DIST_LABEL`; no quantity in
mm is called a distance on the figure.

#### Onset at k = 3, 5, 10, full data set (the headings; rows of Fig. 3's table)

Median (25th–75th percentile) over breaths; every breath is detected in every row.

| Method | k | Threshold | Delay after departure (ms) | Logged displacement at detection, from home (mm) | Early |
|---|---|---|---|---|---|
| VPETS | 3 | 0.115 | +15 (−135 to +40) | 0.076 (0.050–0.098) | 13 / 30 |
| VPETS | 5 | 0.170 | +35 (+20 to +60) | 0.088 (0.067–0.105) | 6 / 30 |
| VPETS | 10 | 0.307 | +90 (+60 to +108) | 0.125 (0.104–0.140) | 2 / 30 |
| Speckle 4 x 7 | 3 | 0.117 mm | +115 (+60 to +137) | 0.133 (0.108–0.158) | 1 / 30 |
| Speckle 4 x 7 | 5 | 0.195 mm | +245 (+165 to +287) | 0.332 (0.216–0.457) | 0 / 30 |
| Speckle 4 x 7 | 10 | 0.390 mm | +370 (+307 to +400) | 1.070 (0.705–1.188) | 0 / 30 |
| Interface T = 0.5 | 3 | 0.111 mm | +135 (+117 to +146) | 0.152 (0.140–0.173) | 0 / 28 |
| Interface T = 0.5 | 5 | 0.186 mm | +272 (+239 to +301) | 0.441 (0.341–0.609) | 0 / 28 |
| Interface T = 0.5 | 10 | 0.372 mm | +408 (+389 to +437) | 1.433 (1.304–1.614) | 0 / 28 |

Thresholds are those of the run drawn (VPETS: reference run A; speckle: run B; the pooled rows use
each run's own rest values, speckle 0.037 mm for run A and 0.039 mm for run B).

#### Numbers per breath shown at k = 10 (from `derived/resp_timeseries.npz`; equal to the rows of Fig. 3's table)

| Run B breath | Peak 3-D (mm) | VPETS: delay (ms), displacement (mm) | Speckle: delay (ms), displacement (mm) | Departure to 0.3 mm (ms) |
|---|---|---|---|---|
| 6  | 16.20 | +120, 0.147 | +380, 1.070 | 260 |
| 7  | 14.18 | +100, 0.136 | +400, 1.167 | 270 |
| 8  | 13.73 | +100, 0.124 | +400, 1.083 | 270 |
| 9  | 14.50 | +170, 0.105 | +470, 1.200 | 330 |
| 10 | 15.93 | +40, 0.130  | +290, 0.673 | 220 |

| Filmed-run breath | Peak 3-D (mm) | Interface: delay (ms), displacement (mm) | Departure to 0.3 mm (ms) |
|---|---|---|---|
| 17 | 14.00 | +451, 1.684 | 256 |
| 18 | 15.03 | +420, 1.663 | 232 |
| 19 | 14.27 | +398, 1.515 | 232 |
| 20 | 14.49 | +417, 1.309 | 264 |
| 21 | 16.33 | +406, 1.292 | 264 |

For the five breaths shown, median (range): VPETS +100 ms (+40 to +170), 0.130 mm (0.105 to
0.147); speckle +400 ms (+290 to +470), 1.083 mm (0.673 to 1.200); interface +417 ms (+398 to
+451), 1.515 mm (1.292 to 1.684). At k = 5 the same breaths read VPETS +70 ms (+30 to +120),
speckle +300 ms (+130 to +370), interface +284 ms (+253 to +298); at k = 3, +50 ms (+10 to +90),
+170 ms (+60 to +260), +139 ms (+120 to +151).

#### What k = 10 does to the interface panel, and the check render

- At the start of every breath the interface first moves about +0.45 mm (peak of this first lobe
  over the 28 filmed breaths: 0.39 to 0.49 mm, 10.6 to 13.3 rest standard deviations) and then
  reverses into the main axial excursion; in (c) this is the small bump and notch on each rise.
  The k = 10 level (0.372 mm) lies just under the top of that bump, so all 28 detections are made
  on the bump, near its peak. The panel still shows an onset and the triangles sit on their own
  breaths, but the number is fragile: at k = 12 the median delay is +476 ms with a 75th percentile
  of +721 ms, and at k = 13 it is +714 ms (one-off check on the stored track). At T = 0.25 the
  k = 10 level (0.425 mm) is not reached on the bump and the delay is +747 ms (718–765).
- The speckle panel at k = 10 is readable: the level (0.390 mm) is above the logged rest level and
  below the 0.8 to 2.6 mm plateaus, and the crossing is on the rise of each breath.
- `figures/resp_timeseries_k5_check.{png,pdf}` is the same figure with all three methods at k = 5
  (0.170, 0.195 mm, 0.186 mm; delays 35 ms (20–60), 245 ms (165–287), 272 ms (239–301)). It is a
  check file for comparison, not part of the manuscript set. At k = 5 the interface level is on the
  flank of the first bump and the VPETS threshold is crossed by single rest pulses (visible as thin
  white stripes in the shading; 6 of 30 breaths are flagged before departure against 2 of 30 at
  k = 10).

#### How the stretches were chosen

- Run B: breaths 6 to 10, window 21.2 to 44.8 s of the motion phase: unchanged from Fig. 2(a), so
  panel (a) is that figure's lower trace (same series, threshold and shading at k = 10; asserted
  equal in the derive script).
- Filmed run: of the 24 runs of five consecutive filmed breaths (video covers breaths 2 to 29),
  breaths 17 to 21 have peak 3-D excursions closest to the run B stretch (sorted peaks 14.00,
  14.27, 14.49, 15.03, 16.33 mm against 13.73, 14.18, 14.50, 15.93, 16.20 mm; summed absolute
  difference 1.42 mm, next best 1.68 mm for breaths 19 to 23). Window 67.12 to 90.72 s of that
  run's trajectory clock: the same length and the same 2.01 s lead before the first departure.
  Video placed on the arm clock by the "shape" alignment, as in Fig. 3's table.

#### What a reader could misread

- **Two runs.** Panel (c) is a different run from (a) and (b): different breaths, different time
  axis, no common clock. Only the x label "separate run" says so on the figure; the caption must.
  The breaths were matched in amplitude only.
- **The headings are not the breaths shown.** Each heading is the median (25th–75th percentile)
  over the full data set (30 or 28 breaths); the five triangles of a panel are five of those
  breaths (medians +100, +400, +417 ms here).
- **Departure lines.** Measured from home instead of from each rest's own median position, the
  departure fell on the previous breath's return on 7 of 30 array-run breaths, among them breaths
  8 and 10 of this stretch; with the rest-position rule the departure precedes the 0.3 mm crossing
  by 220 to 330 ms in all five breaths and every triangle is on its own breath. One breath outside
  the stretch (run A, breath 13) is not repaired by the rule (see Fig. 3's notes). The earlier-rule
  figure can be regenerated with `VPETS_PAPER_OLD_DEPARTURE=1` (both derive scripts, then the
  figure script).
- **Breath 10 is detected early relative to the others (VPETS +40 ms, speckle +290 ms).** Its rest
  was the noisiest of the five (logged 0.05 to 0.17 mm from home in its last 0.6 s); the likely
  reason, not checked further, is that the departure, defined from the median rest position, then
  comes late relative to the first motion.
- **The speckle estimate is re-zeroed every breath using the arm log.** The vertical drops of the
  green trace are that re-zeroing, not the tracker returning home; a tracker running alone would
  carry the plateaus (0.8 to 2.6 mm here) forward and accumulate them.
- **The speckle tracker under-reads.** Its peak magnitude is 71 to 82 % of the logged peak in these
  five breaths. It is plotted as returned, not rescaled.
- **Panel (c): the interface trace is below the logged 3-D trace because it measures one axis**,
  not because it tracks badly. The notch on each rise is axial z changing sign.
- **Equal k is not an equal operating point** across methods; see Fig. 3.
- **Time scale.** At 23.6 s across 2.78 in, 100 ms is about 0.85 pt: the VPETS triangles sit
  essentially on the grey lines and the three delays cannot be read off the traces; the headings
  carry the numbers.
- **The 6.1 Hz oscillation in the last rest of (a)** (from about 21.6 s) is the one discussed in
  the Fig. 2 notes ("The oscillation in the last rest shown"): 2 of 16 rests, not in the arm log.
- **Logarithmic axes.** Values under 0.01 mm (including the exact zero at each speckle re-zero) run
  off the bottom of (b) and (c).
- **Detection marks cover only the five breaths shown**; the start of the next breath at the right
  edge carries no line or triangle.

## Additional figure (draft, for a decision): `exp3_gates`

### DRAFT figure: `exp3_gates`

### Caption draft: `exp3_gates`

**Fig. X.** Normalized distance on time gates of the received record at the onset of a tilt about
the focus and at the onset of a translation. The 80 µs record (120–200 µs after the fire) was cut
into gates; each gate's distance is the squared difference from the reference summed over the 238
channels and the gate's samples, divided by the reference energy in that gate, and is shown as
(distance − μ_rest)/σ_rest of that gate over the still recording. The reference for every gate is
the one whole-record medoid of the run's own still recording. (a), (b) Experiment 3, tilt about
the fiducial at the focus: (a) logged tilt (black) and logged fiducial displacement from home
(grey); (b) distance above rest for the gates 120–140, 140–160, 160–180, 180–196 µs (echoes from in
front of the focus), 196–200 µs (focal echo, 88 % of the reference energy) and the whole record
(black). (c), (d) Experiment 2, one breath (translation of the whole phantom; run A, 14th breath):
(c) logged 3-D displacement from home; (d) as (b). Dashed line: 10 SD. Short ticks above the traces
mark each gate's detection (first two consecutive pulses over 10 SD), one row per gate in the
legend order. Broken lines: gates holding under 1 % of the reference energy (120–140 µs: 0.08 %,
rest distance 0.23; 140–160 µs: 0.29 %, rest distance 0.07). The 180–200 µs gate (96 % of the
energy) is not drawn; it lies on the whole-record trace. Under the tilt the gates in front of the
focus (140–196 µs) crossed 10 SD one pulse (10 ms) before the focal gate in the run shown (logged
tilt 0.053° against 0.056°) and 20–100 ms before it in the repeat (0.054–0.062° against 0.065°).
Under translation the same gates also crossed before or with the focal gate (before it on 39 of
45 gate–breath pairs in run A and 21 of 45 in run B; median lead 0–40 ms), and the logged motion
of each gate's material at its detection under tilt (27–105 µm) lies inside the range of logged
displacement at which the same gate detected under translation (15–394 µm over 30 breaths). Pulse
times are on the arm clock with a lag of +5 ms; the lag shifts all gates together and does not
change their order.

Panel letters: four, (a)–(b) down the left column (tilt), (c)–(d) down the right (breath).

Choices made in the draft figure:

- **Units.** The y axis is "Distance above rest (SD)" = (distance − μ_rest)/σ_rest per gate, not
  `paper_style.DIST_LABEL`: the gates' floors differ by a factor of about 15 (μ_rest 0.015–0.23)
  and their noise by a factor of about 4 (σ_rest 0.015–0.07), so only in SD units is every gate's
  threshold the same horizontal line. The axis is symmetric-log, linear below 3 SD.
- **Gates drawn.** 120–140, 140–160, 160–180, 180–196, 196–200 µs in `paper_style.SEQ_COLORS`
  (early to late) and the whole record in black. The fourth tiling gate, 180–200 µs, is in the
  table but not drawn (indistinguishable from the whole record); its part in front of the focal
  echo, 180–196 µs, is drawn instead.
- **Focal gate.** 196–200 µs. The per-sample reference energy first exceeds 10 % of its largest
  value at 196.0 µs in all four runs and keeps rising to the end of the record (the focal echo is
  cut by the end of the record at 200 µs). It holds 88 % of the reference energy, so it is
  meaningful, and it dominates the whole-record distance.
- **Breath drawn.** Run A, 14th of 15 breaths (index 13): the breath whose whole-record 10 SD
  detection displacement (100 µm) is nearest the run's median (100 µm).

#### Method notes

- One reference per run: the whole-record medoid of the still recording (pulse index 273 and 892
  of 1000 in the experiment 3 runs 144756 and 145013; 148 and 575 in the experiment 2 runs A and
  B). Gate floors are over the other 999 still pulses, timing-slip pulses included.
- Experiment 2 here is self-referenced (own still-recording medoid, own still-recording floor).
  This differs from the manuscript's experiment 2 analysis, which uses the motion-phase medoid of
  the other run; displacements and delays below are therefore not the Fig. 3 numbers.
- Gates are cut on the stored sample index; per-channel receive offsets (at most 2.1 µs) are ignored.
- Checks: the whole-record gate reproduces Fig. 5 for run 144756 (μ_rest 0.0186, σ_rest 0.0254,
  detection at 1.15 s, tilt 0.056°, fiducial 68 µm; repeat 0.065°, 36 µm); the energy-weighted sum
  of the four tiling gates equals the whole-record distance to 1e-15.

#### Geometry assumed for the lever arm

A gate at time t holds echoes from material about c (197.6 µs − t)/2 in front of the focus, with
c = 1482 m/s, the same path out and back, on the acoustic axis. For an element at polar angle θ
the same delay corresponds to 1/cos θ times that distance (cos θ = 0.59–0.97 over the array, mean
0.81), so the distances are lower bounds, by about 1.2 on average. Off-axis scatterers are not
modelled. "Logged motion of the gate's material" is |p + ω × r| at the gate's detection, p the
logged fiducial displacement, ω the logged rotation vector, r the on-axis point at the gate
centre [range: near edge, far edge]. The calibration record in the run files puts the phantom
(6 cm thick) with its front face 30 mm in front of the fiducial; on that geometry the on-axis
material of the 120–140 µs gate and of most of the 140–160 µs gate is water in front of the
phantom (the reference energy starts to rise at about 155 µs). This was not checked independently.

#### Table (10 SD, lag +5 ms)

Gate properties (ranges over the four runs):

| Gate (µs) | Share of reference energy | μ_rest | On-axis distance in front of the focus (mm) | Note |
|---|---|---|---|---|
| 120–140 | 0.08 % | 0.22–0.23 | 43–58 | low energy, noise-dominated |
| 140–160 | 0.29 % | 0.068–0.073 | 28–43 | low energy |
| 160–180 | 3.5–3.6 % | 0.020–0.021 | 13–28 | |
| 180–200 | 96.1 % | 0.018–0.020 | −2–13 | ≈ whole record |
| 180–196 | 7.7–7.9 % | 0.015–0.017 | 1–13 | |
| 196–200 (focal) | 88.2–88.4 % | 0.018–0.020 | −2–1 | focal echo |
| 120–200 (whole) | 100 % | 0.018–0.020 | | |

Experiment 3 (tilt about the focus), detection on the spiral out. "Material" = logged motion of
the gate's on-axis material at detection, centre [near, far]; "rotation part" = lever arm at the
gate centre × tilt.

| Gate (µs) | 144756: time (s) | tilt (°) | fiducial (µm) | material (µm) | rotation part (µm) | 145013: time (s) | tilt (°) | fiducial (µm) | material (µm) | rotation part (µm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 120–140 | 1.76 | 0.183 | 29 | 145 [125, 165] | 160 | 1.44 | 0.101 | 63 | 129 [117, 140] | 88 |
| 140–160 | 1.14 | 0.053 | 61 | 81 [76, 86] | 33 | 1.14 | 0.055 | 89 | 105 [101, 109] | 34 |
| 160–180 | 1.14 | 0.053 | 61 | 71 [67, 76] | 19 | 1.22 | 0.062 | 52 | 64 [58, 70] | 22 |
| 180–200 | 1.15 | 0.056 | 68 | 67 [63, 70] | 5 | 1.24 | 0.065 | 36 | 33 [26, 40] | 6 |
| 180–196 | 1.14 | 0.053 | 61 | 63 [60, 67] | 7 | 1.15 | 0.054 | 80 | 84 [80, 87] | 7 |
| 196–200 (focal) | 1.15 | 0.056 | 68 | 64 [63, 65] | 0 | 1.24 | 0.065 | 36 | 27 [26, 29] | 0 |
| 120–200 (whole) | 1.15 | 0.056 | 68 | | | 1.24 | 0.065 | 36 | | |

(The fiducial column interpolates the logged magnitude, as Fig. 5 does; the material column uses
interpolated components, which is why the focal gate's material motion is a few µm under the
fiducial value.)

Experiment 2 (translation), 15 breaths per run, median [min, max] over breaths. "Before
departure" = breaths on which the gate was already over 10 SD before the logged 0.05 mm departure
(the rests between breaths are not quiet). "Before / with / after focal" = breaths on which the
gate detected before, on the same pulse as, after the focal gate.

| Gate (µs) | Run A: displacement (µm) | delay (ms) | before departure | before / with / after focal | Run B: displacement (µm) | delay (ms) | before departure | before / with / after focal |
|---|---|---|---|---|---|---|---|---|
| 120–140 | 562 [435, 792] | 300 [260, 990] | 0 | 0 / 0 / 15 | 1139 [909, 1404] | 370 [330, 2180] | 0 | 0 / 0 / 15 |
| 140–160 | 89 [15, 268] | 30 [−60, 670] | 4 | 14 / 1 / 0 | 141 [83, 394] | 80 [−300, 710] | 3 | 10 / 4 / 1 |
| 160–180 | 91 [45, 264] | 40 [−30, 680] | 2 | 11 / 3 / 1 | 146 [79, 394] | 100 [−300, 720] | 2 | 6 / 6 / 3 |
| 180–200 | 100 [27, 264] | 60 [−50, 680] | 2 | 2 / 13 / 0 | 143 [95, 394] | 90 [−300, 720] | 4 | 1 / 14 / 0 |
| 180–196 | 88 [23, 268] | 0 [−300, 170] | 7 | 14 / 1 / 0 | 131 [87, 394] | 80 [−300, 210] | 4 | 5 / 9 / 1 |
| 196–200 (focal) | 87 [27, 264] | 60 [−50, 680] | 2 | | 143 [95, 394] | 90 [−300, 720] | 4 | |
| 120–200 (whole) | 100 [27, 264] | 60 [−50, 680] | 2 | 2 / 13 / 0 | 143 [95, 394] | 90 [−300, 720] | 4 | 1 / 14 / 0 |

Within a breath, over the four gates 140–160, 160–180, 180–196 and 196–200 µs, the spread (latest
minus earliest) of the detection delay is 50 ms [10, 980] in run A and 20 ms [0, 510] in run B,
and the spread of the logged displacement at detection is 34 µm [4, 149] and 20 µm [0, 100].
Largest logged rotation during the breaths: 0.03° in both runs.

Size of the response once the motion is large (median normalized distance): over the held 1° tilt,
0.87–0.89 (120–140), 1.6 (140–160), 2.0 (160–180), 2.0–2.1 (180–196), 1.5–1.6 (focal), 1.6–1.7
(whole); over breath pulses more than 1 mm from home, 1.1, 2.5–2.7, 14–15, 9.6–9.7, 2.3–2.4, 3.6.

#### The geometric confound

A 1° tilt about the focus moves on-axis material 13–43 mm in front of it by 0.2–0.75 mm (and
material 3–9 cm from the pivot by 0.5–1.6 mm), so gates in front of the focus are expected to
respond first under tilt from geometry alone. At the moment of detection, however, the tilt is
only 0.05–0.07°: the rotation part of the motion of the on-axis material is 7–34 µm for the gates
140–196 µs, smaller than the logged translation of the fiducial itself at the same
instants (52–89 µm). Each of these gates detects under tilt when its material has, by the log,
moved 63–105 µm (focal gate: 27–64 µm), which is inside the range at which the same gate detects
under pure translation (run A 15–268 µm, median 87–91 µm; run B 79–394 µm, median 131–146 µm). No
gate with usable energy responds at less motion than translation needs, and the lead of the
pre-focal gates over the focal gate (10 ms; 20–100 ms) is also present under pure translation
(they detect before the focal gate on most breaths of run A and about half of run B). The order
of the gates therefore does not go beyond what the logged fiducial wander can explain.

The one gate that departs is 120–140 µs: under tilt it crosses 10 SD at a tilt of 0.10–0.18° with
its on-axis material at 129–145 µm by the log, while under translation it needs 435–1404 µm. This
gate holds 0.08 % of the reference energy, its rest distance is 0.23 (noise-dominated), by the
calibration geometry its on-axis material is water in front of the phantom, and the lever-arm
model may not apply to whatever it does contain (off-axis material up to 9 cm from the pivot
moves 160–290 µm at these tilts). Two onsets; not interpreted further.

#### HEADLINE TAKEAWAY

The gates do not separate the two cases. At 10 SD the echoes from in front of the focus (140–196
µs) cross threshold with or just before the focal echo under tilt (10 ms earlier in one run,
20–100 ms in the other; tilt 0.053–0.062° against 0.056–0.065°), but they lead the focal gate in
the same way under pure translation, and every gate with usable energy detects under tilt at a
logged motion of its own material (27–105 µm, most of it the 36–89 µm wander of the fiducial
itself) that is within the range at which it detects translation (15–394 µm). With two tilt runs
and one onset each, the data neither show nor exclude a response to tilt beyond the translation
of the focus; the only gate that responds at less motion than translation needs (120–140 µs) holds
0.08 % of the energy and is noise-dominated.

## Supplementary figure: `interface_threshold`

### Caption draft

**Fig. S#. Where the two thresholds of the interface tracker fall on the B-mode data.** (a) One rest
frame of the scanner recording of the filmed run (frame 1802, 60.1 s into the recording), cropped
around the water/phantom interface; water is above, the phantom below. The white box is the region
of interest (ROI, 23.3 mm wide by 10.0 mm deep). The orange lines mark the interface position found
with T = 0.25 (dashed) and with T = 0.5 (solid). The frame is the rest frame whose two positions are
closest to their medians over all rest frames. (b) The ROI signal of that frame (brightness summed
across the ROI, divided by its maximum, interpolated 16-fold) against depth, with the two
thresholds and the first crossing of each from the water side (hollow marker T = 0.25, filled
marker T = 0.5). Behind it: median (black), 25th–75th percentile (dark grey) and range (light grey)
of the signal over all 936 rest frames. Depth is measured from the median T = 0.5 position over the
rest frames (62.5 mm image depth), positive into the phantom. The surface line is preceded by a
band of weaker echo about 2.2 mm deep that is continuous with it: the signal rises from below 0.01
in open water to 0.46 (25th–75th percentile 0.45–0.48) of the peak at the foot of the steep rise
without a dip. T = 0.25 is crossed on this band, 1.21 mm (1.20–1.23 mm) in front of the T = 0.5
crossing, which lies at the foot of the steep rise (0.09 mm past it).

### Notes (numbers; `derive_interface_threshold.py` prints all of them)

Recording `exp2/vpets/2026_NOV/15/Image18.wmv`, 3570 frames, 0.2333 mm per pixel (ruler). Rest
frames: the 936 flagged `in_rest` in `../edge_track_image18_aligned.csv`. Both tracks reproduce the
stored ones to their 4 printed decimals (T = 0.5: `../edge_track_image18.csv` and the aligned table,
ROI offsets identical; T = 0.25: `derived/method_comparison_edge_track.csv`). Values are median
(25th–75th percentile) unless stated.

Definitions. Foot of the interface rise: the shallow end of the contiguous run of row-to-row
increases that are at least half the steepest increase in front of the peak (on the measured rows).
"Level in front of the surface" = the largest signal at or in front of the foot. The signal has no
dip between the band and the rise, so this level is the signal at the foot and moves with the
definition of the foot; three alternatives are given: (i) a rise defined at one third of the
steepest increase, (ii) the largest value 4 px or more in front of the peak row (the rule behind
the "0.44" in `edge_tracker.py`), (iii) the same foot rule applied to the slope of the interpolated
signal, which lands inside the first steep row interval. Open water: more than 3.5 mm in front of
the foot.

1. Crossings, rest frames (n = 936). T = 0.25: 61.26 mm image depth (61.25–61.31). T = 0.5:
   62.49 mm (62.46–62.52). Separation per frame 1.21 mm (1.20–1.23), range 1.17–1.31 mm (5.2 px).
   Slope of the signal at the crossing: 0.20 per mm at T = 0.25, 0.59 per mm at T = 0.5 (3 times
   steeper). The T = 0.5 crossing is 0.09 mm (0.06–0.12) past the foot and 0.6–0.9 mm in front of
   the peak.
2. Level in front of the surface, rest frames: 0.46 (0.45–0.48), 95th percentile 0.49, maximum
   0.56. Alternatives: (i) 0.46 (0.45–0.47), 95th 0.48, maximum 0.49; (ii) 0.44 (0.41–0.45), 95th
   0.46, maximum 0.48; (iii) 0.50 (0.50–0.51), 95th 0.51, maximum 0.53. Open water: at most 0.003.
   The band (signal over 0.02 up to the foot) is 2.20 mm deep (2.19–2.22).
3. Share of rest frames in which the level reaches 0.25 / 0.3 / 0.4 / 0.45 / 0.5: 100 / 100 / 100 /
   76 / 3.3 % (31 frames). By (i): 100 / 100 / 100 / 70 / 0 %. By (ii): 100 / 100 / 97 / 27 / 0 %.
   By (iii): 100 / 100 / 100 / 100 / 65 %. The T = 0.25 crossing lies on the band in 936 of 936
   rest frames (1.14 mm in front of the foot, never less than 1.03 mm); the signal never re-crosses
   0.25 before the peak, and it is monotonic between the two crossings (and from 0.05 to the peak)
   in 936 of 936. In 27 rest frames the T = 0.5 crossing itself lies in front of the foot.
4. All frames (n = 3570, rest and motion). Separation 1.23 mm (1.18–1.25), range 0.42–1.46 mm.
   Level in front of the surface 0.46 (0.44–0.48), 5th–95th percentile 0.35–0.52, range 0.29–0.57.
   Shares reaching 0.25 / 0.3 / 0.4 / 0.45 / 0.5: 100 / 99.9 / 87 / 63 / 12 % (434 frames); by (i)
   99 / 95 / 79 / 45 / 0.9 %; by (ii) 100 / 99.9 / 82 / 23 / 0.4 %; by (iii) 100 / 100 / 93 / 80 /
   48 %. T = 0.25 crossing in front of the foot in 3570 of 3570 frames, more than 0.5 mm in front
   in 3195 (89 %). Monotonic between the crossings in 3523 (98.7 %); no re-crossing of 0.25 in any
   frame. T = 0.5 crossing in front of the foot in 322 frames (9 %). Open water at most 0.007.
5. What the band is. It is present in every one of the 100 ROI columns (band brightness over that
   column's maximum: 0.31–0.47, median 0.35), it joins the surface line without a dark gap, and it
   is the same in every rest frame (correlation of a rest frame's band with the mean band 0.99,
   minimum 0.96), so it is not noise. It is streaky rather than uniform: across-column coefficient
   of variation 0.25 on one row of the band (0.14 for the band's row mean) against 0.08 on the peak
   row and 0.08 for a strip inside the phantom. It travels with the surface: in the 544 frames with
   the interface more than 3 mm shallower than at rest the level in front of the surface is still
   0.39 (0.36–0.43), on rows where the rest frames show at most 0.006. It is also present outside
   the ROI (0.28–0.75 on five other 23 mm wide blocks of columns of the frame shown). The evidence
   therefore supports an echo skirt attached to the water side of the surface line (off-axis energy
   of the bright surface echo or the phantom's own surface layer; the recording cannot tell these
   apart), and not a haze in the water that is independent of the surface.
6. Limits. The recording is an 8-bit, log-compressed, lossy screen capture: 30 % (26–34 %) of the
   ROI columns are clipped at 255 on the peak row, so the peak is under-read and every fraction of
   it slightly over-read; "0.25 of the peak" is a fraction of displayed brightness, not of echo
   amplitude. One recording, one ROI.

### Verdict on "0.5 lies above the clutter in front of the phantom surface in our images"

Supported only narrowly, and not as worded. At rest the band tops out at 0.46 of the peak (0.44 by
the rule the threshold was chosen with), so 0.5 is above it, but by 0.04, and the T = 0.5 crossing
sits at the very foot of the steep rise (0.09 mm past it), not clear of the band. The band has no
upper edge: it merges into the rise without a dip, and depending on where the foot is put the
level reaches 0.5 in 0 to 3 % of rest frames and in 0.4 to 12 % of all frames (48 % by the one
definition that places the foot inside the first steep interval). "Clutter" suggests something in
the water that is separate from the surface; what is there is a skirt of the surface echo that
moves with the surface. What the data do support without qualification: T = 0.25 is crossed on
this skirt in every frame, 1.2 mm in front of the T = 0.5 crossing, where the signal is three
times shallower.

Suggested wording: "Third, T was evaluated at the published 0.25 of the interface peak and at 0.5.
In our images the surface echo is preceded by a weaker band about 2 mm deep that rises to 0.46 of
the peak (Fig. S#); T = 0.25 is crossed on this band, 1.2 mm in front of the surface line, whereas
T = 0.5 is crossed at the foot of the steep rise of the surface line itself."
