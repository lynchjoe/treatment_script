# Draft captions and caption notes: manuscript figures 1 to 5 and two additional figures

One section per figure: the draft caption, then notes with every number behind it and the numbers that differ from `report.md`. Figures are in `figures/` as PNG (600 dpi) and PDF.

## Figure 1: `exp1_resolution`

## Caption draft: `exp1_resolution`

**Fig. 1.** Response of the normalized distance to small offsets of the phantom from home.
(a) Axial z sweep and (b) lateral y sweep through home (each 100 pulses/s, 1 mm/s, ±3 mm, 10
cycles = 20 passes through home; only the central ±300 µm and ±900 µm are shown). Grey dots:
individual pulses; line: median in bins of 16.7 µm (a) and 50 µm (b); band: 25th–75th percentile.
(c) Lateral x and (d) rotation about axial z measured with still holds: each point is the median
of the normalized distance over the last 10 s of a 15 s hold (whisker: 25th–75th percentile over
those pulses), plotted at the mean logged offset or angle during the same 10 s; filled markers are
holds at an offset, hollow markers the holds at home that precede and follow each of them (every
offset is reached from home; 3 visits per offset; lateral x ±0.1 to ±0.4 mm, 49 holds; rotation
±0.1°, ±0.2°, ±0.3°, 37 holds). Dashed lines: thresholds μ_rest + 3σ_rest from the 10 s still
recording at the start of the same run, over all rest pulses (dark) and with the timing-slip pulses
(normalized distance > 0.06, about 6 % of rest pulses) excluded (light). Vertical ticks in (a) and
(b): median offset at which the distance first exceeds the all-pulse threshold for two consecutive
pulses, walking outward from logged home, over the 20 half-passes on that side. Offsets and angles
are the logged arm pose relative to its mean during the still recording, in the element-table
frame. Lateral x and rotation are shown as holds because in their sweeps the distance does not
return to the floor at logged home.

### Numbers for the caption / text

Thresholds (normalized distance), from each run's own still recording:

| Panel | Run | Rest, all pulses (mean ± SD) | Rest, slip excluded | 3 SD, all rest pulses | 3 SD, slip pulses excluded |
|---|---|---|---|---|---|
| (a) | axial z sweep, 100 pulses/s, 1 mm/s, ±3 mm | 0.0173 ± 0.0249 | 0.0110 ± 0.0032 | 0.092 | 0.021 |
| (b) | lateral y sweep, 100 pulses/s, 1 mm/s, ±3 mm | 0.0176 ± 0.0257 | 0.0113 ± 0.0034 | 0.095 | 0.022 |
| (c) | lateral x holds, 100 pulses/s | 0.0179 ± 0.0255 | 0.0116 ± 0.0033 | 0.094 | 0.022 |
| (d) | rotation holds (about axial z), 100 pulses/s | 0.0169 ± 0.0239 | 0.0110 ± 0.0031 | 0.089 | 0.020 |

Crossings of the shown sweeps, median [25th, 75th percentile] over half-passes, element-table frame:

| Panel | Threshold | − side | + side | Half-passes with a crossing (−, +) |
|---|---|---|---|---|
| (a) axial z | 3 SD, all rest pulses | 63 [52, 72] µm | 55 [50, 74] µm | 20 of 20, 20 of 20 |
| (a) axial z | 3 SD, slip excluded | 23 [16, 31] µm | 24 [12, 43] µm | 17 of 20, 16 of 20 |
| (b) lateral y | 3 SD, all rest pulses | 319 [295, 329] µm | 307 [301, 321] µm | 20 of 20, 20 of 20 |
| (b) lateral y | 3 SD, slip excluded | 62 [49, 92] µm | 47 [39, 72] µm | 19 of 20, 18 of 20 |

(The remaining half-passes were already over the threshold at the pulse nearest logged home and are
left out of the median.)

Ranges of the per-side medians over ALL sweep runs (`../exp1_resolution_table.csv`, 17 runs: 5
axial, 4 lateral y, 4 lateral x, 4 rotation; 10 and 100 pulses/s; 0.2, 1 and 5 mm/s or 0.2, 1 and
2 °/s):

| Motion | 3 SD, all rest pulses | 3 SD, slip pulses excluded |
|---|---|---|
| Axial z | 49–72 µm | 10–33 µm |
| Lateral y | 260–331 µm (266–331 µm at 1 mm/s) | 11–97 µm (47–97 µm at 1 mm/s; 11–15 µm at 0.2 mm/s) |
| Lateral x | 70–202 µm | 16–89 µm, from under half of the half-passes |
| Rotation | 0.009–0.19°, inconsistent between runs | 0.004–0.038°, 0 to 5 of 20 half-passes per side: not usable |

Holds (medians of the normalized distance per hold):

| Panel | Level (element frame) | Logged offset | Hold medians | Over 3 SD all / slip excluded |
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
| Headline threshold | (b), slip pulses excluded, in `exp1_report.py` | (a), all rest pulses | choice for the manuscript; both drawn |
| Lateral y range, threshold (a) | "266–331 µm" (the 1 mm/s runs) | 260–331 µm over all runs | the 0.2 mm/s run (260, 270 µm) is included in the all-run range |
| Lateral y range, threshold (b) | "47–97 µm" (1 mm/s) | 11–97 µm over all runs | same; report.md gives the slow run separately (11–15 µm) |
| Rotation range, threshold (b) | "not usable" | 0.004–0.038° listed, still not usable | listed for completeness only |

### Addition: numbers at 5 SD and 10 SD (no figure change)

### Figure 1 (`exp1_resolution`): additional numbers at 5 SD and 10 SD

The Figure 1 caption in `captions.md` is unchanged, and the figure is unchanged: 3 SD over all rest
pulses is the dark dashed line with the crossing ticks, 3 SD with the slip pulses excluded the light
line. This file only adds the numbers needed to quote experiment 1 at the 10 SD threshold used in
experiment 2. Source: `derive_exp1_crossings.py` -> `derived/exp1_crossings_all_runs.csv`,
`derived/exp1_crossings_holds.csv`, `exp1_crossings_table.md` (every run, every side).

Rule, identical to the one behind Figure 1: threshold = μ_rest + k σ_rest over ALL quiet pulses of
the same run; each pass split at the logged zero crossing; walking outward from home, the first
point where two consecutive pulses are over threshold, linearly interpolated; median over the 20
half-passes on each side of home. Sides are in the element-table frame. The 3 SD rows reproduce
`../exp1_resolution_table.csv` exactly.

#### Numbers at 5 SD and 10 SD

##### Thresholds (normalized distance) of the four runs shown in Figure 1

| Panel | Run | 3 SD | 5 SD | 10 SD | 3 SD, slip pulses excluded |
|---|---|---|---|---|---|
| (a) axial z sweep | 093513 | 0.092 | 0.142 | 0.267 | 0.021 |
| (b) lateral y sweep | 100826 | 0.095 | 0.146 | 0.274 | 0.022 |
| (c) lateral x holds | 114739 | 0.094 | 0.145 | 0.273 | 0.022 |
| (d) rotation holds | 120058 | 0.089 | 0.137 | 0.256 | 0.020 |

Over the 17 sweep runs the 10 SD threshold is 0.22–0.31, the 5 SD threshold 0.12–0.17.

##### Crossings of the two sweeps shown in Figure 1, median [25th, 75th percentile]

| Panel | Threshold | − side | + side | Half-passes with a crossing (−, +) |
|---|---|---|---|---|
| (a) axial z | 3 SD | 63 [52, 72] µm | 55 [50, 74] µm | 20 of 20, 20 of 20 |
| (a) axial z | 5 SD | 80 [71, 84] µm | 73 [63, 91] µm | 20 of 20, 20 of 20 |
| (a) axial z | 10 SD | 105 [87, 116] µm | 110 [94, 118] µm | 20 of 20, 20 of 20 |
| (b) lateral y | 3 SD | 319 [295, 329] µm | 307 [301, 321] µm | 20 of 20, 20 of 20 |
| (b) lateral y | 5 SD | 425 [411, 435] µm | 419 [400, 442] µm | 20 of 20, 20 of 20 |
| (b) lateral y | 10 SD | 603 [595, 614] µm | 629 [610, 639] µm | 20 of 20, 20 of 20 |

The 10 SD crossing of (b), about 600–630 µm, lies inside the ±900 µm shown in Figure 1 (b); the
10 SD line itself is not drawn there.

##### Numbers for the text: axial z and lateral y, range of the per-side medians

"100 Hz, 1 mm/s" is the two runs per motion at 100 pulses/s and 1 mm/s with ±3 mm extent: axial z
093513 and 095704; lateral y 094058 and 100826 (4 per-side medians each). "All runs" is every sweep
of that motion: axial z 5 runs (adds 092106 at 5 mm/s, 095957 at 10 pulses/s, 104705 at 0.2 mm/s,
±0.5 mm), lateral y 4 runs (adds 101118 at 10 pulses/s, 105420 at 0.2 mm/s, ±1 mm).

| Motion | Threshold | 100 Hz, 1 mm/s | All runs |
|---|---|---|---|
| Axial z | 3 SD | 54–65 µm | 49–72 µm |
| Axial z | 5 SD | 70–80 µm | 68–85 µm |
| Axial z | 10 SD | 101–110 µm | 82–122 µm |
| Lateral y | 3 SD | 279–319 µm | 260–331 µm |
| Lateral y | 5 SD | 396–425 µm | 385–425 µm |
| Lateral y | 10 SD | 557–629 µm | 557–666 µm |

At 10 SD every half-pass of every axial z and lateral y run has a crossing (200 of 200 and 160 of
160): none starts over threshold at home and none fails to cross. At 5 SD, 6 of 200 axial
half-passes start over threshold (5 of them in the 10 pulses/s run); at 3 SD, 18 of 200. Lateral y
has none at any of the three.

Search range and sweep extent: crossings are searched within 1.5 mm of home, or the sweep extent
where smaller. The largest single 10 SD crossing is 148 µm (axial z; smallest extent ±0.5 mm) and
679 µm (lateral y; smallest extent ±1 mm), so all 10 SD crossings are inside both limits and nothing
is extrapolated.

Candidate sentence: "At the 10 SD threshold used in experiment 2, the distance crossed threshold at
101–110 µm axially and 557–629 µm in lateral y (medians per side of home, 100 pulses/s, 1 mm/s;
82–122 µm and 557–666 µm over all sweep runs), against 54–65 µm and 279–319 µm at 3 SD."

##### Lateral x and rotation: still holds against the 10 SD line

Hold value: median over the last 10 s of a 15 s hold; 3 visits per offset level.

Lateral x (run 114739, 10 SD = 0.273, 5 SD = 0.145, 3 SD = 0.094):

| Level | Hold medians | Over 10 SD | Over 5 SD | Over 3 SD |
|---|---|---|---|---|
| home (25 holds) | 0.012–0.088 | 0 | 0 | 0 |
| −0.1 mm / +0.1 mm | 0.037–0.086 / 0.025–0.042 | 0 / 0 | 0 / 0 | 0 / 0 |
| −0.2 mm / +0.2 mm | 0.109–0.139 / 0.081–0.092 | 0 / 0 | 0 / 0 | 3 / 0 |
| −0.3 mm / +0.3 mm | 0.108–0.141 / 0.100–0.135 | 0 / 0 | 0 / 0 | 3 / 3 |
| −0.4 mm / +0.4 mm | 0.212–0.294 / 0.139–0.144 | 1 / 0 | 3 / 0 | 3 / 3 |

Plain statement: the lateral x holds do not reach 10 SD within the ±0.4 mm tested. One hold of 24
offset holds is over it (one of the three −0.4 mm visits, 0.294 against 0.273); the +0.4 mm holds sit
at about half the 10 SD line. The 10 SD displacement in lateral x is therefore above 0.4 mm on the
+ side and at about 0.4 mm or above on the − side; the holds give a lower bound, not a value.

Rotation about axial z (run 120058, 10 SD = 0.256, 5 SD = 0.137, 3 SD = 0.089):

| Level | Hold medians | Over 10 SD | Over 5 SD | Over 3 SD |
|---|---|---|---|---|
| home (19 holds) | 0.013–0.032 | 0 | 0 | 0 |
| −0.1° / +0.1° | 0.027–0.030 / 0.038–0.074 | 0 / 0 | 0 / 0 | 0 / 0 |
| −0.2° / +0.2° | 0.075, 0.135, 0.714 / 0.111–0.187 | 1 / 0 | 1 / 1 | 2 / 3 |
| −0.3° / +0.3° | 0.148–0.160 / 0.336–0.358 | 0 / 3 | 3 / 3 | 3 / 3 |

Plain statement: at 10 SD the rotation holds are one-sided. All three +0.3° holds are over the line;
none of the three −0.3° holds is (0.148–0.160, about 0.6 of the line). The single −0.2° hold over
10 SD (0.714) is an isolated visit: the other two visits to the same angle read 0.075 and 0.135. So
the largest angle tested, 0.3°, exceeds 10 SD in one direction only, and "0.3°" cannot be quoted as
the 10 SD rotation without that qualification.

##### Lateral x and rotation sweeps at 10 SD: does the per-pass rule give usable numbers?

Half-passes over the four sweep runs of each motion (160 per motion):

| Motion | Threshold | With a crossing | Over threshold at home (both nearest pulses) | Nearest pulse over | Never cross | Per-side medians |
|---|---|---|---|---|---|---|
| Lateral x | 3 SD | 123 | 37 | 52 | 0 | 70–202 µm |
| Lateral x | 5 SD | 133 | 27 | 41 | 0 | 88–276 µm |
| Lateral x | 10 SD | 156 | 4 | 13 | 0 | 184–598 µm |
| Rotation | 3 SD | 80 | 80 | 106 | 0 | 0.009–0.185° |
| Rotation | 5 SD | 103 | 57 | 82 | 0 | 0.012–0.216° |
| Rotation | 10 SD | 139 | 21 | 46 | 0 | 0.019–0.381° |

Lateral x: at 10 SD almost every half-pass has a floor to leave (4 of 160 start over threshold), so
the rule runs, but the result is not a usable single number. The per-side medians span 184–598 µm
over the four runs (184–383 µm in the two 100 Hz, 1 mm/s runs) and the quartiles within one side
are as wide as 77–393 µm and 110–504 µm. The largest single crossing is 767 µm, inside the smallest
extent (±1 mm).

Rotation: not usable at 10 SD either. 21 of 160 half-passes still start over threshold (14 of them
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

**Fig. X.** Onset of a breath and positions on the breathing loop for three motion-sensing methods
(experiment 2, simulated respiration). Thresholds are in each method's own rest-noise units (SD for
VPETS and the edge tracker, noise units for the speckle tracker), so equal k is not an equal
operating point across methods; (c) is what makes them comparable. Time reference for all rows: the
logged departure of a breath, the last time before the breath that the logged 3-D distance of the
phantom from that rest's own median position rises through 0.05 mm (arm log, 125 samples/s; the
rest runs from the previous breath's return under 0.3 mm to this breath's rise over 0.3 mm, without
its first 0.3 s). The distance is taken from the rest position and not from home because the arm
rested up to 0.12 mm from home between breaths; measured from home, the departure was assigned to
the previous breath's return on 7 of 30 array-run breaths, an error in the reference event, not a
choice of operating point. One breath (run A, breath 13) keeps a departure 0.68 s before its rise
under this rule too, because the arm oscillated by more than 0.05 mm about its rest position during
that rest; it is kept in the statistics. Markers are medians over breaths and bars span the 25th to
75th percentile over breaths; a bar narrower than its marker is hidden by it (edge T = 0.5 at 3 SD
and the 1 mm gate in (a)). Breaths detected before the departure ("early") are kept in the
statistics as negative delays.

What the breaths are, per method. VPETS: 30 breaths, two array runs of 15 pooled, each run tested
against the home reference (blind medoid) of the other; detection = first 2 consecutive pulses over
floor mean + k SD, searched from 0.3 s before the departure; pulse-to-arm clock lag +5 ms. Speckle
tracker (4 sub-apertures of 7 elements): the same 30 breaths and lag; detection = first 2
consecutive pulses with the displacement relative to 0.3 s before the departure over k noise
units. Edge tracker (Thomas et al. 2021): 28 breaths of one filmed arm-only run; detection = first
video frame after the planned inhale start with |dz_i| > k SD (>= 1 mm for the gate); video placed
on the arm clock by the "shape" alignment; filled = interface threshold T = 0.5 (rest-noise SD
0.037 mm), hollow = T = 0.25 (SD 0.043 mm). The edge displacement dz_i is measured from its mean
over the rest frames, the same "rest mean + k SD" rule as the other thresholds.

**(a)** Logged 3-D displacement from home at detection and **(b)** delay after the logged
departure; median (25th–75th percentile); early / detected breaths. The last column gives the
displacement at detection measured from the rest position instead of from home (not drawn).

| Row | Displacement from home (mm) | Delay (ms) | Early | Displacement from rest position (mm) |
|---|---|---|---|---|
| VPETS 3 SD | 0.076 (0.050–0.098) | +15 (−135 to +40) | 13 / 30 | 0.078 (0.028–0.093) |
| VPETS 5 SD | 0.088 (0.067–0.105) | +35 (+20 to +60) | 6 / 30 | 0.092 (0.076–0.100) |
| VPETS 10 SD | 0.125 (0.104–0.140) | +90 (+60 to +108) | 2 / 30 | 0.121 (0.107–0.131) |
| Edge T = 0.5, 3 SD | 0.152 (0.140–0.173) | +135 (+117 to +146) | 0 / 28 | 0.157 (0.136–0.176) |
| Edge T = 0.5, 5 SD | 0.441 (0.341–0.609) | +272 (+239 to +301) | 0 / 28 | 0.405 (0.328–0.588) |
| Edge T = 0.5, 1 mm gate | 8.63 (8.31–9.01) | +786 (+769 to +806) | 0 / 28 | 8.61 (8.29–8.99) |
| Edge T = 0.25, 3 SD | 0.279 (0.223–0.370) | +229 (+202 to +268) | 0 / 28 | 0.264 (0.214–0.362) |
| Edge T = 0.25, 5 SD | 1.127 (1.021–1.234) | +375 (+353 to +390) | 0 / 28 | 1.096 (1.004–1.221) |
| Edge T = 0.25, 1 mm gate | 9.94 (9.63–10.13) | +839 (+809 to +865) | 0 / 28 | 9.93 (9.63–10.10) |
| Speckle 3 noise units | 0.133 (0.108–0.158) | +115 (+60 to +137) | 1 / 30 | 0.134 (0.112–0.156) |
| Speckle 5 noise units | 0.332 (0.216–0.457) | +245 (+165 to +287) | 0 / 30 | 0.340 (0.209–0.458) |
| Speckle 10 noise units | 1.070 (0.705–1.188) | +370 (+307 to +400) | 0 / 30 | 1.109 (0.736–1.176) |

VPETS and speckle delays are multiples of the 10 ms pulse period (medians over an even number of
breaths can end in 5).

The displacement from home is kept as the plotted quantity. It is not fully consistent with the new
reference event, since a breath that starts 0.1 mm from home is already "0.1 mm displaced" before
it moves; the medians of the two measures agree within 0.04 mm in every row, and the largest
difference is the VPETS 3 SD lower quartile (0.050 mm from home, 0.028 mm from the rest position).

With run A breath 13 left out (the rows it touches; 29 breaths): VPETS 3 SD 0.071 mm
(0.050–0.091), +20 ms (−120 to +40), 12 / 29 early; 5 SD 0.089 mm (0.066–0.105), +30 ms
(+20 to +60), 6 / 29; 10 SD 0.126 mm (0.105–0.141), +90 ms (+60 to +100), 2 / 29. Speckle 3 units
0.138 mm (0.110–0.160), +120 ms (+60 to +140), 1 / 29; 5 units 0.336 mm (0.213–0.457), +250 ms
(+180 to +290), 0 / 29; 10 units 1.070 mm (0.673–1.190), +370 ms (+300 to +400), 0 / 29. No median
moves by more than 5 ms (half a pulse period, the step between the medians of 30 and of 29 values)
or 0.005 mm, so the breath is kept. The edge rows do not contain it.

No rest frame (of 936) is over any edge level with this zero, for either T.

Notes on the edge zero (not for the caption proper). As published, dz_i is measured from the first
image (figure `method_comparison_as_published`). For T = 0.5 this changes nothing: the rest mean is
+0.0014 mm, the same frame is the detection in all 28 breaths under all three criteria, and every
T = 0.5 number above is identical with either zero. For T = 0.25 the as-published track holds a
standing offset of +0.144 mm during the rests against a 3 SD level of 0.128 mm, so 588 of 936 rest
frames are over the level, 28 of 28 breaths are flagged before the departure (25 already over at
the last frame before the planned start), and the 3 SD row reads 0.038 mm (0.028–0.054) and
−190 ms (−197 to −178), which is not a detection of the breath. Its 5 SD row is partly affected
(0.112 mm (0.082–0.125), +98 ms (+45 to +107), 6 of 28 early, 59 rest frames over) and its 1 mm
gate reads 10.52 mm (10.15–10.88), +872 ms (+838 to +885).

Alternative timing (medians; displacement, delay, early). VPETS at clock lag −15 / +25 ms:
3 SD 0.073 / 0.086 mm, −5 / +35 ms, 15 / 11 early; 5 SD 0.076 / 0.100 mm, +15 / +55 ms, 7 / 6;
10 SD 0.093 / 0.140 mm, +70 / +110 ms, 1 / 2. Speckle at −15 / +25 ms: 3 units 0.107 / 0.168 mm,
+90 / +140 ms, 2 / 1; 5 units 0.281 / 0.493 mm, +230 / +280 ms, 0 / 0; 10 units 0.902 / 1.250 mm,
+355 / +395 ms, 0 / 0. Edge on the first-motion alignment (80 ms earlier): T = 0.5: 3 SD 0.097 mm,
+55 ms, 2 early; 5 SD 0.213 mm, +192 ms; gate 6.61 mm, +706 ms. T = 0.25: 3 SD 0.189 mm, +149 ms;
5 SD 0.597 mm, +295 ms; gate 7.77 mm, +759 ms (as published, first-motion: 3 SD 0.028 mm, −184 ms,
28 early; 5 SD 0.057 mm, +19 ms, 12 early; gate 8.50 mm, +792 ms).

**(c)** Loop positions (of 32) found on more than 90 % of breaths against the worst-region
false-match rate (share of pulses or images elsewhere on the loop that match a position's
reference), at k = 3, 5, 10, 20 (labels). Counts are the mean of the two reference / test splits
(range in brackets); the false-match rate is the larger of the two. No rate is zero, so none is
clipped at the axis minimum. The two edge lines nearly coincide and their k = 20 markers overlap.
The speckle entries use the track re-zeroed 0.3 s before each departure, so they follow the
departure rule; the VPETS and edge entries do not depend on it.

| k | VPETS | Edge T = 0.5 | Edge T = 0.25 | Speckle 4 x 7 |
|---|---|---|---|---|
| 3 | 7 (7–7), 0.016 % | 7.5 (7–8), 47 % | 10.5 (10–11), 49 % | 1.5 (1–2), 0.09 % |
| 5 | 9 (9–9), 0.032 % | 11 (10–12), 53 % | 14.5 (13–16), 57 % | 4 (4–4), 0.19 % |
| 10 | 12.5 (12–13), 0.13 % | 21 (20–22), 63 % | 28.5 (25–32), 68 % | 7 (7–7), 9.7 % |
| 20 | 15 (14–16), 0.24 % | 32 (32–32), 71 % | 32 (32–32), 75 % | 8 (8–8), 27 % |

Departure rule, record of the change. `method_comparison_departure_check.md` (script
`check_method_comparison_departure.py`) lists the 7 breaths (run A: 8, 10, 11, 13; run B: 8, 10,
13; gap from departure to rise 0.58 to 2.02 s against a normal 0.24 s) and every row under the
earlier rule, the earlier rule without those breaths, and two candidate replacements. Under the
earlier rule the rows read: VPETS 0.084 / 0.092 / 0.126 mm, 0 / +30 / +80 ms, 14 / 7 / 3 early;
edge T = 0.5 +135 / +278 / +796 ms; edge T = 0.25 +234 / +386 / +856 ms; speckle 0.125 / 0.336 /
0.972 mm, +85 / +240 / +360 ms, 3 / 2 / 0 early. `VPETS_PAPER_OLD_DEPARTURE=1` reproduces them
(`derived/method_comparison_old_departure.npz`).

### Numbers that differ from report.md

| Quantity | report.md | Here | Why |
|---|---|---|---|
| Edge T = 0.5, 3 SD delay | 256–336 ms (table), "about 210–440 ms (3 to 5 SD)" in the summary | +55 ms (first-motion) to +135 ms (shape) | New time reference: logged departure instead of planned inhale start. The departure is a median 199 ms (188–231 ms) after the planned start in the filmed breaths. The report's "43 ms" is the FIRST exceedance of 0.05 mm from home after the planned start, which rest jitter of the arm triggers early; it is not the same event. |
| Edge T = 0.5, 5 SD delay | 402–482 ms | +192 to +272 ms | same |
| Edge T = 0.5, 1 mm gate delay | 910–990 ms | +706 to +786 ms | same |
| Edge displacement at detection (T = 0.5) | 0.10–0.15, 0.21–0.44, 6.6–8.6 mm | 0.097–0.152, 0.213–0.441, 6.61–8.63 mm | unchanged (same frames, same log) |
| VPETS positions found at 3 SD | 6 | 7 (both directions) | `resp_vpets_output.txt` and `resp_vpets_regions.csv` both give 7; the report's 6 looks like a slip |
| VPETS positions found at 5 SD | 8–9 | 9 (both directions) | same source; both directions give 9 |
| VPETS false-match, worst region, 20 SD | 0.2 % | 0.24 % | rounding only |
| VPETS 10 SD displacement, delay | 0.09–0.14 mm, 50–120 ms (range over runs and lags) | 0.125 mm, +90 ms pooled at +5 ms (0.093–0.140 mm, +70 to +110 ms over the lags) | departure from the rest position instead of from home (+10 ms on the median); pooled over both runs instead of per run |
| VPETS 3 SD, 5 SD delay | about 0 ms; 0–80 ms | +15 ms (−5 to +35 over lags); +35 ms (+15 to +55) | departure rule; pooling |
| VPETS early breaths at 3 / 5 / 10 SD | 5–10, 3–5, 0–3 of 15 per run | 13, 6, 2 of 30 pooled at +5 ms | departure rule (the earlier rule gives 14, 7, 3 of 30) and pooling |
| Speckle 4 x 7 onset | 0.12 / 0.34 / 0.97 mm, 85 / 240 / 360 ms | 0.133 / 0.332 / 1.070 mm, +115 / +245 / +370 ms | departure rule: the departure moves on 23 of 30 breaths and with it the re-zero instant 0.3 s earlier (the earlier rule reproduces 0.125 / 0.336 / 0.972 mm, 85 / 240 / 360 ms) |
| Speckle 4 x 7 positions found, worst false match | 5: 4, 0.2 %; 10: 7, 11 %; 20: 8–9, 32 % | 3: 1.5, 0.09 %; 5: 4, 0.19 %; 10: 7, 9.7 %; 20: 8, 27 % | re-zero instant follows the departure rule (the earlier rule reproduces the columns of `speckle_compare.csv`); the k = 3 row is not tabulated in the report |
| Edge T = 0.25 (all rows) | not in the report | see above | new track |
| Edge zero | first image | mean over the rest frames | "rest mean + k SD" rule; no change at T = 0.5 (rest mean +0.0014 mm, identical detections) |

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
displacement of 68 µm; speckle tracking (green) at the first two consecutive pulses over 5 noise
units (noise unit 0.041 mm, the RMS change of its output over 0.5 s at rest), at 1.54 s, 0.13° and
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
| Speckle 4 × 7 noise unit | 0.041 mm | 0.038 mm |
| Speckle detection, 3 noise units | 0.068°, 66 µm, 1.23 s | 0.062°, 33 µm, 1.23 s |
| Speckle detection, 5 noise units | 0.131°, 65 µm, 1.54 s | 0.105°, 67 µm, 1.46 s |
| Speckle detection, 10 noise units | 0.196°, 136 µm, 1.83 s | 0.206°, 87 µm, 1.85 s |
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

**Fig. X.** Raw time series of the three motion-sensing methods during simulated respiration, with
the logged motion of the phantom and each method's onset detections. Left column: one array run
(run B, 100 pulses per second), breaths 6 to 10 of 15, the same stretch as Fig. 2(a); VPETS and the
speckle tracker are computed from the same pulses. Right column ("Separate run"): the filmed
arm-only run on which the edge tracker was measured, breaths 17 to 21 of 30, on its own time axis;
the two columns are different runs and are not synchronized. Both columns span 23.6 s, measured from
the start of the stretch shown. Logged positions are the arm log (125 samples per second) in the
element-table frame.
**(a)** Logged 3-D displacement of the phantom from home and its lateral x, lateral y and axial z
components (peak 3-D excursion 13.7 to 16.2 mm).
**(b)** VPETS normalized distance to the home reference (blind medoid of run A). Dashed: the 10 SD
threshold, 0.307 (floor of run A's still recording 0.032 ± 0.028). Shading: pulses called home
(distance under the threshold).
**(c)** Magnitude of the displacement reported by the speckle tracker (4 sub-apertures of 7
elements) and the logged 3-D magnitude. The tracker sums steps and drifts, so its estimate is set to
zero 0.3 s before the logged departure of every breath (using the arm log); the trace drops to zero
there. The flat steps of 0.8 to 2.6 mm between breaths are the accumulated error of a summed track
left by the previous breath, reset 0.3 s before each breath's departure for scoring only. Dashed: 5 noise units, 0.195 mm (noise unit 0.039 mm, from run B's still recording).
**(d)** Logged axial z and the interface displacement of the B-mode edge tracker (threshold
T = 0.5, about 13.5 new images per second), measured from its mean over the rest frames.
**(e)** Magnitude of the tracked interface displacement and the logged 3-D magnitude (peak 14.0 to
16.3 mm). The edge tracker measures axial z only (peak 4.1 to 4.7 mm tracked against 4.0 to 4.7 mm
logged), which is why its trace sits below the logged 3-D magnitude. Dashed: 3 SD of its rest noise,
0.111 mm (SD 0.037 mm).
Thin grey vertical lines: logged departure of each breath, the last time before the breath that the
logged 3-D distance from that rest's own median position rises through 0.05 mm (measured from home
instead, the departure fell on the previous breath's return on 7 of 30 array-run breaths, among
them breaths 8 and 10 of this stretch; one breath outside the stretch, run A breath 13, is not
repaired by the rule, see Fig. 3). Triangles: the method's detection of that
breath: VPETS, first 2 consecutive pulses over 10 SD, searched from 0.3 s before the departure;
speckle, first 2 consecutive pulses over 5 noise units from the re-zero instant; edge, first image
after the planned inhale start with the magnitude over 3 SD. For the five breaths shown, delay
after the logged departure and logged 3-D displacement at detection, median (range): VPETS +100 ms
(+40 to +170 ms), 0.130 mm (0.105 to 0.147 mm); speckle +300 ms (+130 to +370 ms), 0.457 mm
(0.155 to 0.517 mm); edge +139 ms (+120 to +151 ms), 0.170 mm (0.122 to 0.179 mm).

#### Numbers per breath shown (from `derived/resp_timeseries.npz`; equal to the rows of Fig. 3's table)

| Run B breath | Peak 3-D (mm) | VPETS 10 SD: delay (ms), displacement (mm) | Speckle 5 units: delay (ms), displacement (mm) | Departure to 0.3 mm (ms) |
|---|---|---|---|---|
| 6  | 16.20 | +120, 0.147 | +290, 0.457 | 260 |
| 7  | 14.18 | +100, 0.136 | +300, 0.481 | 270 |
| 8  | 13.73 | +100, 0.124 | +300, 0.444 | 270 |
| 9  | 14.50 | +170, 0.105 | +370, 0.517 | 330 |
| 10 | 15.93 | +40, 0.130  | +130, 0.155 | 220 |

| Filmed-run breath | Peak 3-D (mm) | Edge 3 SD: delay (ms), displacement (mm) | Departure to 0.3 mm (ms) |
|---|---|---|---|
| 17 | 14.00 | +151, 0.178 | 256 |
| 18 | 15.03 | +120, 0.179 | 232 |
| 19 | 14.27 | +132, 0.151 | 232 |
| 20 | 14.49 | +151, 0.170 | 264 |
| 21 | 16.33 | +139, 0.122 | 264 |

Whole-run values for comparison (same rules): VPETS on run B alone, 15 breaths: +90 ms (−170 to
+170), 0.124 mm (0.076 to 0.149); speckle on run B alone: +270 ms (+130 to +370), 0.407 mm (0.155
to 0.517); edge, 28 breaths: +135 ms (+61 to +187), 0.152 mm (0.110 to 0.204). Fig. 3 pools runs A
and B (30 breaths) for VPETS and speckle and reports the 25th to 75th percentile, not the range.

#### How the stretches were chosen

- Run B: breaths 6 to 10, window 21.2 to 44.8 s of the motion phase: unchanged from Fig. 2(a), so
  panel (b) is that figure's lower trace (same series, threshold and shading; asserted equal in the
  derive script).
- Filmed run: of the 24 runs of five consecutive filmed breaths (video covers breaths 2 to 29),
  breaths 17 to 21 have peak 3-D excursions closest to the run B stretch (sorted peaks 14.00,
  14.27, 14.49, 15.03, 16.33 mm against 13.73, 14.18, 14.50, 15.93, 16.20 mm; summed absolute
  difference 1.42 mm, next best 1.68 mm for breaths 19 to 23). Window 67.12 to 90.72 s of that
  run's trajectory clock: the same length and the same 2.01 s lead before the first departure.
  Video placed on the arm clock by the "shape" alignment, as in Fig. 3.

#### What a reader could misread

- **Two runs.** The right column is a different run from the left: different breaths, different
  time axis, no common clock. Only the header "Separate run" says so on the figure; the caption
  must. The breaths were matched in amplitude only.
- **The departure lines now sit at the start of every breath shown.** Under the earlier rule
  (last rise of the distance FROM HOME through 0.05 mm) the lines of breaths 8 and 10 were 2.0 s
  and 0.86 s ahead of the visible rise, because the arm rested 0.05 to 0.17 mm from home before
  them, and the VPETS and speckle "detections" of breath 8 (−300 ms, −130 ms) were marks on the
  return of breath 7. With the distance taken from each rest's own median position, the departure
  precedes the 0.3 mm crossing by 220 to 330 ms in all five breaths, and every triangle is on its
  own breath (checked on the figure: third and fifth line, at 10.5 s and 19.2 s). The rest offset
  is still visible in (c): the black trace, which is the distance from home, sits at about 0.1 mm
  in the rests before breaths 8 and 10. The earlier-rule figure can be regenerated with
  `VPETS_PAPER_OLD_DEPARTURE=1`.
- **Breath 10 is detected early relative to the others (VPETS +40 ms, speckle +130 ms).** Its rest
  was the noisiest of the five (logged distance 0.05 to 0.17 mm from home in its last 0.6 s); the
  likely reason, not checked further, is that the departure, defined from the median rest
  position, then comes late relative to the first motion.
- **The speckle estimate is re-zeroed every breath using the arm log.** The vertical drops of the
  green trace are that re-zeroing, not the tracker returning home; a tracker running alone would
  carry the plateaus (0.8 to 2.6 mm here) forward and accumulate them.
- **The speckle tracker under-reads.** Its peak magnitude is 71 to 82 % of the logged peak in these
  five breaths (report: 64 %, 72 %, 118 % of the x, y, z excursions). It is plotted as returned,
  not rescaled. On the logarithmic axis this is a small vertical offset.
- **Panel (e): the edge trace is below the logged 3-D trace because it measures one axis**, not
  because it tracks badly; (d) shows it follows axial z. The notch on each rise in (e) is axial z
  changing sign (it first moves +0.4 mm, then negative), which also makes the trace cross the 3 SD
  level twice.
- **Thresholds are in each method's own noise units** (10 SD, 5 noise units, 3 SD) and are not
  equal operating points; see Fig. 3(c).
- **Time scale.** At 23.6 s across 2.8 in, 100 ms is about 0.9 pt: the VPETS triangles sit
  essentially on the grey lines and delays under about 150 ms cannot be read off the figure; the
  numbers are in the caption.
- **The 6.1 Hz oscillation in the last rest of (b)** (from about 21.6 s) is the one discussed in
  the Fig. 2 notes ("The oscillation in the last rest shown"): 2 of 16 rests, not in the arm log.
- **Logarithmic magnitude axes.** (c) and (e) are logarithmic so that the 0.1 to 0.2 mm thresholds
  are visible beside a 15 mm excursion; values under 0.01 mm (including the exact zero at each
  speckle re-zero) run off the bottom of the axis.
- **Detection marks cover only the five breaths shown**; the start of the next breath at the right
  edge of each column carries no line or triangle.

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
