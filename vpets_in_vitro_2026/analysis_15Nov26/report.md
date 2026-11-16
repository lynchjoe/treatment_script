# VPETS in vitro, 15 Nov 2026: results and approach

Data: `/Volumes/T7/VPETS_invitro/` (read-only). Scripts, tables and figures: this folder.
Liver array (238 receive channels, 60 V / 5 A), gel phantom on a UR5 arm, fiducial at the array
focus at home. An independent review of the two method re-creations against the papers is
summarised near the end.

## Summary

| | VPETS | Edge detection on B-mode (Thomas 2021) | Sub-aperture speckle tracking (Pernot 2004, Marquet 2006/2011) |
|---|---|---|---|
| What it outputs | one number per pulse (L2) | interface depth, one axis | 3-D displacement, summed from steps |
| Onset of a breath: logged 3-D displacement at detection | 0.09–0.14 mm (10 std) | 0.10–0.15 mm (3 std), 0.21–0.44 mm (5 std), 6.6–8.6 mm (1 mm gate) | 0.12 mm (3), 0.34 mm (5), 0.97 mm (10 noise units), 4 x 7 layout |
| Delay after the arm leaves home | 50–120 ms | about 210–440 ms (3 to 5 std) | 85 / 240 / 360 ms |
| Loop positions of 32 found on > 90 % of breaths | 12–13 (10 std), 14–16 (20 std) | 20–22 (10 std), 32 (20 std) | 7 (10), 8–9 (20), 4 x 7 layout |
| ... while wrongly matching elsewhere (worst region) | 0.1–0.2 % of pulses | 63–70 % of images | 11–32 % of pulses |
| Sees motion along | all axes and rotation, unsigned | imaging depth only (array z) | all three, but under-reads lateral (64–86 % of y) and drifts |
| Latency per estimate | one transmit, no waveform leaves the boards | 74 ms per new image (13.5 images / s) | 0.75–7.5 ms (25 layouts), transfer-dominated for large sub-apertures |
| Experiment 3: tilt at detection | 0.05–0.06° | not recorded | 0.05–0.07° (3), 0.08–0.13° (5), 0.14–0.27° (10 noise units) |

Thresholds are in each method's own rest-noise units, so "3 std" is not the same operating point
across columns; the false-match row is what makes them comparable.

Main findings:

1. **Experiment 1.** VPETS leaves its 3-standard-deviation floor at 10–33 µm of axial motion and
   47–97 µm of lateral y motion (threshold from the quiet phase without the high-pulse population),
   or 49–72 µm and 266–331 µm with every quiet pulse counted. Lateral x and rotation cannot be read
   from the sweeps; the still holds put them near 0.1–0.3 mm and 0.1–0.2°.
2. **Experiment 2, home.** A home reference found blind (medoid of the motion-phase pulses) in one
   run detects every rest of the other run at a threshold of 10 standard deviations, with nothing
   beyond 0.5 mm called home.
3. **Experiment 2, regions.** VPETS finds fewer loop positions than the trackers claim to, but
   almost never matches the wrong place. The edge tracker and the speckle tracker "find" more
   positions as tolerance widens only because their output repeats at many places on the loop.
4. **Speckle tracking does not follow lateral motion faithfully on this data.** The best
   paper-described configuration (track point 10 mm in front of the focus) recovers 64–86 % of the
   y excursion and 33–64 % of x, with 1.4–4 mm error per breath.
5. **Frame sign.** The logged array-frame y is opposite in sign to the element coordinates stored in
   the run files. This needs checking by a person; nothing was changed.
6. **Experiment 3.** With the focus held still and the phantom tilted, VPETS and the speckle tracker
   both detect at 0.05–0.07°. The speckle tracker then reports 1.2–2 mm of displacement (up to
   15 mm for some layouts) while the logged fiducial moved under 0.1 mm.

## Conventions

**L2 / reference energy.** Every VPETS value in this report is the L2 norm divided by the
reference energy. The L2 norm of a pulse is the sum, over all receive channels and samples, of
(waveform − reference waveform)². The reference energy is the same sum of the reference waveform
squared, so the ratio is the difference expressed as a fraction of the echo itself:

| L2 / reference energy | Meaning |
|---|---|
| 0 | identical to the reference |
| 1 | the difference is as large as the echo |
| about 2 | an unrelated echo of the same strength (fully decorrelated) |
| above 2 | decorrelated and stronger than the reference |

For two echoes of equal energy with correlation coefficient ρ, L2 / reference energy = 2(1 − ρ).

**Position.** Displacements and angles are the robot arm's LOGGED pose (125 samples per second),
expressed in the array frame (x, y lateral; z along the acoustic axis), relative to the pose
during the still recording at the start of the same run ("home").

**Thresholds.** "k standard deviations" means the mean plus k times the standard deviation of
L2 / reference energy over still pulses at home. For the trackers the unit is the standard
deviation (edge) or RMS short-term wander (speckle) of their own output with the arm still.

**Known artefact.** On about 6 % of pulses the L2 at rest is about 0.12 instead of about 0.01
(a one-sample timing slip; receive board index 11 carries about 45 % of it). It is left in the
data; where it changes a result, both versions are given.

**Clocks.** In the full-waveform runs the array program's start latency was not measured. The
pulse-to-arm lag is taken as +5 ms, uncertain by about ±20 ms (cross-breath waveform matches
give 0–10 ms; the speckle track gives −10 ± 20 ms). The scanner video has no shared clock; see
the edge-tracker section.

## Experiment 1: VPETS spatial resolution

Script `exp1_report.py`; table `exp1_resolution_table.md` (all 17 sweeps); figures
`figures/exp1/` (one per run, one overview per motion, one per still-hold run).

**Approach.** Each run has a 10 s quiet phase at home, then sweeps through home. The threshold is
the quiet-phase mean + 3 standard deviations, given twice: (a) all quiet pulses, (b) quiet pulses
without the high population. Each pass is split at the logged zero crossing; walking outward from
home, the crossing is the first point where two consecutive pulses are over threshold. Values
are the median over half-passes, per side of home.

| Motion | (b) without the high pulses, threshold about 0.02 | (a) all quiet pulses, threshold about 0.09 |
|---|---|---|
| Axial | 10–33 µm | 49–72 µm |
| Lateral y (1 mm/s) | 47–97 µm | 266–331 µm |
| Lateral x | 16–89 µm, from under half of the half-passes | 70–202 µm |
| Rotation | not usable | 0.009–0.19°, inconsistent between runs |

- **Lateral x and rotation.** During those sweeps the L2 at logged home is already above
  threshold (b) on most half-passes, so there is no floor to leave. In the rotation sweeps the L2
  minimum is 0.05–0.18° away from zero logged angle in some runs.
- **Still holds** (`exp1_holds_*.png`) are the better evidence for those two. Rotation: ±0.1°
  holds sit between (b) and (a); ±0.2° holds exceed (a) in 5 of 6. Lateral x: ±0.1 mm holds sit
  between (b) and (a); (a) is exceeded from 0.2–0.3 mm.
- **Slow sweeps read low** with this per-pass rule (lateral y: 11–15 µm at 0.2 mm/s against
  47–97 µm at 1 mm/s), because more pulses per micron give more chances of two noisy pulses in a
  row.
- **Cleanest runs:** axial 09:35, lateral y 10:08, lateral x 10:50 (threshold (a) only),
  rotation 10:59 (curve shape only).

Earlier first-look material on the same runs is in `FIRST_LOOK.md`.

## Experiment 2: simulated respiration

Runs: two array runs of 15 varied breaths at 100 pulses per second with full waveforms (14:28 =
run A, 14:34 = run B), and one arm-only run of 30 breaths filmed on the scanner (14:18,
`Image18.wmv`). Breath loop: about 4 mm (x), 15 mm (y), 5 mm (z) peak to peak, peak speed about
30 mm/s, a rest of about 1.6 s at home between breaths. The video and the array runs are
different runs; they are compared through the logged arm displacement.

### Edge detection on B-mode (Thomas et al. 2021)

Script `edge_tracker.py`; output `edge_tracker_output.txt`; figures `figures/exp2/edge_*.png`.

**Approach.** Section II-B of the paper as written: a region of interest over the water/phantom
interface, brightness summed across the width and normalised to its maximum, 16-fold piecewise
cubic Hermite interpolation, first crossing of a threshold T from the water side, displacement
relative to the first image, region of interest translated with the interface. The motion
prediction, robot control and gating of the paper are not implemented.

- **Scale and rate:** 0.233 mm per pixel from the depth ruler; the scanner delivers about 13.5 new
  images per second inside a 30 frames per second file.
- **Threshold T = 0.5** of the interface peak, set just above a clutter haze in front of the
  surface. This is a judgement call and it matters: the peak excursion reads 4.2–5.0 mm for T
  between 0.05 and 0.7.
- **What it measures:** array z only, with gain 1.01–1.03. The 4 mm x and 15 mm y motion is
  invisible to it, as the method is published.
- **Rest noise:** 0.037 mm; no tracking failures.
- **Alignment.** The video starts on logged breath 2 and covers breaths 2–29 (breath-height
  correlation 0.997; neighbouring choices give −0.14 to −0.20). Aligning on the first frame of
  motion and aligning on the shape of the main motion differ by 80 ms; both are reported.

| Onset criterion | Delay after planned inhale start | Logged 3-D displacement at detection |
|---|---|---|
| 3 std (0.11 mm) | 256–336 ms | 0.10–0.15 mm |
| 5 std (0.19 mm) | 402–482 ms | 0.21–0.44 mm |
| 1 mm (the paper's gate) | 910–990 ms | 6.6–8.6 mm |

Ranges run from the first-motion to the shape alignment. The logged displacement first exceeds
0.05 mm a median 43 ms after the planned start. The 1 mm gate fires late because z first moves
+0.4 mm and then goes negative while the phantom is already travelling in y.

### Speckle tracking (Pernot 2004, Marquet 2006, Marquet 2011)

Code: the last section of `common/speckle.py` (functions `paper_*`). Notes with per-paper
citations: `speckle_recreation_notes.md`. Scripts `speckle_validate.py`, `speckle_diagnose.py`,
`speckle_tracks.py`, `speckle_latency.py`, `speckle_compare.py`; figures `figures/speckle/`.

**Approach.** Compact sub-apertures (a centre element and its neighbours) spread to maximise the
angles between their axes; delay-and-sum on receive to the track point; 1-D normalised
cross-correlation between successive acquisitions with a three-point parabolic peak; least-squares
inversion of the time shifts (Pernot eqs. 1–3); steps summed. No filtering, weighting or
rejection. The later papers add nothing to the algorithm; Marquet 2006 gives the only timing
breakdown (about 200 µs per sub-aperture, about 3 ms transfer, under 1 ms computation, under 5 ms
in total) and Marquet 2011 uses 4 elements per sub-aperture.

**What the data forced.**

- **Receive-only sub-apertures.** These runs hold one transmit per pulse, from all elements, in
  eight interleaved groups aimed at eight points. The papers transmit from each sub-aperture in
  turn. The sensitivity matrix therefore uses (mean transmit direction + receive axis) / c
  instead of twice the receive axis; the transmit term was checked against the data along z (0.75
  measured, 0.81 modelled). This doubles lateral noise gain and raises the echo strength.
- **Track point.** The bright echo at the focus arrives 197.6 µs into a record that ends at
  200 µs, and it is not a translating point target (located from raw arrival times it moves 1:1
  in z but only −0.16 to −0.27 of the lateral motion). The tracker is therefore run on speckle
  10 mm in front of the focus, which is also Pernot's own choice.
- **Sampling and rate.** 5 MHz sampling of a 750 kHz echo, and 100 acquisitions per second
  against the papers' 10–20 (ten times more steps to sum).
- **Timing slip.** Each slip pulse leaves a permanent offset in a summed track. Left in.

**How well it follows the motion** (4 sub-apertures of 7 elements, track point 10 mm in front,
logged lateral axes reversed, median over 15 breaths): 64 %, 72 % and 118 % of the x, y and z
excursions, with 1.4, 4.0 and 0.9 mm RMS error per breath; several mm accumulated over a run. With
a window on the bright echo at the focus instead, y comes out at 40 % and x at 12 %.

**Frame sign.** On speckle the y estimate is −0.7 to −0.9 times the logged y with no z
dependence, in both runs and at three gate depths: the logged array-frame y is opposite in sign
to `channels/xyz_m`. The x sign is not settled (logged x is always 0.267 times logged y in these
runs). The scoring below does not depend on either sign.

### VPETS: home detection and regions of the breathing loop

Scripts `resp_gram.py` (pulse-to-pulse L2 table), `resp_vpets_study.py`, `onset_vpets.py`;
figures `figures/exp2/vpets_*.png`.

**Home.** The medoid of each run's motion-phase pulses (the pulse with the smallest summed
distance to all others) is found without the arm log; it lies 0.04–0.07 mm from logged home. Used
as the reference for the OTHER run, the floor is 0.032 ± 0.028.

| Threshold | L2 / reference energy | At-home pulses under it | Rests detected | Farthest pulse called home |
|---|---|---|---|---|
| 3 std | 0.12 | 78–84 % | 94 % | 0.27–0.40 mm |
| 5 std | 0.17 | 88–92 % | 94–100 % | 0.30–0.46 mm |
| 10 std | 0.31 | 97 % | 100 % | 0.32–0.50 mm |
| 20 std | 0.58 | 99 % | 100 % | 0.36–0.50 mm |
| 50 std | 1.4 | 100 % | 100 % | 0.58–0.73 mm |

About 10 standard deviations is the threshold that reliably detects home. The rests are not
quiet (the arm is still settling), which is why 3 standard deviations misses a fifth of at-home
pulses.

**Onset of each breath** (two consecutive pulses over threshold; ranges cover both runs and the
clock uncertainty):

| Threshold | Logged 3-D displacement at detection | Delay after logged departure | Breaths already over threshold before departure |
|---|---|---|---|
| 3 std | 0.07–0.10 mm | about 0 ms | 5–10 of 15 |
| 5 std | 0.08–0.10 mm | 0–80 ms | 3–5 of 15 |
| 10 std | 0.09–0.14 mm | 50–120 ms | 0–3 of 15 |

**Regions.** Each breath is given a progress value from the arm log (inhale 0 to 0.5, exhale 0.5
to 1, by arc length). For N positions, one is home and the others are evenly spaced in progress,
each about 1 mm of path long. A region's reference is the medoid of the reference run's pulses
inside it. On each breath of the other run the region is found if a pulse inside it has L2 under
the threshold; a false match is a pulse under threshold elsewhere on the loop.

| Positions asked for | Found on > 90 % of breaths at 10 std | at 20 std |
|---|---|---|
| 1 (home) | 1 | 1 |
| 2 | 1 | 1 |
| 4 | 2 | 2 |
| 8 | 4 | 4 |
| 16 | 7 | 7–8 |
| 32 | 12–13 | 14–16 |

- Positions near home are found on every breath; those toward end-inhale on few. The breaths
  differ in amplitude there by more than the roughly 0.3 mm over which one reference matches, and
  at peak speed the phantom moves 0.3 mm between pulses.
- False matches stay at or below 0.2 % of pulses up to 20 standard deviations. At 50 the
  references far from home match most of the loop.
- **Not asked for, shown as an upper bound:** if every moving pulse of the other run may serve as
  a reference, the best match is at L2 0.01–0.03 with a median position error of about 0.1 mm
  everywhere on the loop.

### Comparison: onset of motion, regions found, latency against receptive field

Scripts `edge_region_study.py`, `speckle_compare.py`, `speckle_tradeoff_fig.py`; tables
`edge_regions.csv`, `speckle_compare.csv`; figure `figures/speckle/speckle_latency_tradeoff.png`.

**Onset.** See the summary table. For the speckle tracker each breath is scored on the
displacement relative to its estimate 0.3 s before the logged departure, which removes the
accumulated drift using the arm log and so favours it. Best layouts (8 x 3, 12 x 7, 6 x 19)
detect at 0.09–0.10 mm and +40 ms at 3 noise units, and 0.16–0.18 mm and +120–145 ms at 5, with
3–5 of 30 breaths flagged before departure at 3 noise units.

**Regions (32 positions, found on > 90 % of breaths; false matches as a fraction of pulses or images elsewhere on the loop).**

| Threshold | VPETS found | VPETS false, worst region | Edge found | Edge false, median / worst | Speckle 4 x 7 found | Speckle false, median / worst |
|---|---|---|---|---|---|---|
| 3 std | 6 | 0.02 % | 7–8 | 1 % / 39–47 % | – | – |
| 5 std | 8–9 | 0.03 % | 10–12 | 2 % / 52 % | 4 | 0.0 % / 0.2 % |
| 10 std | 12–13 | 0.1 % | 20–22 | 4 % / 63 % | 7 | 0.0 % / 11 % |
| 20 std | 14–16 | 0.2 % | 32 | 10 % / 70 % | 8–9 | 0.4 % / 32 % |

- **Edge tracker.** One depth value occurs at several places on the loop (inhale and exhale
  branches, and near home), so a region cannot be told from its twin. The published method does
  not resolve this and it was left unresolved; it also updates only 13.5 times per second.
- **Speckle tracker.** The same pattern holds across layouts: single-element sub-apertures "find"
  22–32 positions at 10–20 noise units with 20–70 % worst-case false matches; large sub-apertures
  find 3–5.

**Latency against receptive field (speckle tracking).** Latency = sequential acquisition (one
transmit per sub-aperture, 200 µs each) + RF transfer (bytes at this system's bulk readout rate of
37 MB/s, a planning figure, so a lower bound) + computation (single-threaded numpy on this Mac).

| Layout (sub-apertures x elements) | Acquisition + transfer + computation = total (ms) | Calculated focal width (mm) | Distance where correlation with home < 0.9 (mm) | Rest noise (mm) |
|---|---|---|---|---|
| 3 x 1 | 0.60 + 0.06 + 0.09 = 0.75 | 32.7 | 0.56 | 0.067 |
| 4 x 1 | 0.80 + 0.09 + 0.10 = 0.98 | 32.7 | 0.59 | 0.041 |
| 4 x 7 | 0.80 + 0.61 + 0.10 = 1.51 | 9.2 | 0.52 | 0.038 |
| 4 x 19 | 0.80 + 1.64 + 0.11 = 2.56 | 4.8 | 0.18 | 0.031 |
| 8 x 7 | 1.60 + 1.21 + 0.14 = 2.95 | 9.1 | 0.46 | 0.030 |
| 12 x 7 | 2.40 + 1.82 + 0.18 = 4.40 | 9.1 | 0.45 | 0.027 |
| 12 x 19 | 2.40 + 4.93 + 0.21 = 7.54 | 5.0 | 0.31 | 0.031 |

- **The trade-off.** More elements per sub-aperture narrow the field (33 mm down to 5 mm), so
  the echo decorrelates after less motion (about 0.6 mm for one element, 0.1–0.3 mm for 13–19),
  and multiply the RF to transfer. More sub-apertures lower the noise (0.067 to 0.027 mm) at
  200 µs and one more block of RF each. The full 25-layout table is in `speckle_compare.csv`.
- **Layout 12 x 3 is an outlier** (noise 0.16 mm); not investigated.
- **VPETS for comparison:** one transmit per estimate, the L2 is computed on the boards and one
  number per board leaves the hardware. Its end-to-end latency was not measured in this work; the
  only evidence is a hint of 3.5 ± 1.2 ms arrival lag in an experiment 1 run.
- **Edge tracker:** bounded by the scanner at about 74 ms per new image; the paper reports under
  1 ms for the tracking computation itself.

## Experiment 3: motion with a stationary focus

Runs 14:47 and 14:50: cone pivot about the fiducial, 1° half-angle, 5 s spiral out, three 20 s
revolutions, 5 s spiral back. Logged fiducial wander: 30–80 µm standard deviation. Scripts
`raw_l2_trace.py`, `onset_vpets.py`, `speckle_compare.py`.

| Method | Threshold | Logged tilt at detection, spiral out | Notes |
|---|---|---|---|
| VPETS | 3 std | 0.01–0.05° | returns under threshold at 0.01–0.03° |
| VPETS | 5 std | 0.05–0.06° | returns at 0.01–0.06° |
| VPETS | 10 std | 0.05–0.06° | returns at 0.02–0.07° |
| Speckle (typical layout) | 3 noise units | 0.05–0.07° | |
| Speckle | 5 noise units | 0.08–0.13° | |
| Speckle | 10 noise units | 0.14–0.27° | |

- **VPETS** L2 is saturated (0.5–3.9) for the whole held tilt and repeats each revolution. At
  the moment of detection the logged fiducial is 35–140 µm from home, which is within the range
  VPETS responds to as translation, so these runs alone cannot attribute the detection to the
  tilt.
- **Speckle tracker** reads 1.2–2 mm of displacement at the held 1° tilt for most layouts, and
  3–15 mm for the 13-element layouts, while the logged fiducial moved under 0.1 mm and the track
  point 10 mm in front of it moved about 0.17 mm. Correlation with home falls below 0.9 at
  0.06–0.26° depending on layout.
- **Latency against receptive field** is the same table as in experiment 2; single-element
  sub-apertures hold correlation to 0.20–0.26° and 13-element ones to about 0.06°.
- The edge tracker was not recorded for this experiment.

## Departures from the published methods

| Method | Departure | Effect |
|---|---|---|
| Edge tracker | Input is a lossy screen recording at 13.5 new images / s, not raw B-mode at 27.5 Hz | coarser timing; held frames still creep slightly |
| Edge tracker | No shared clock; aligned by breath pattern and first motion | onset timing uncertain by about 80 ms |
| Edge tracker | Prediction, robot compensation and gating not implemented | only the tracking is compared |
| Speckle | Sub-apertures formed on receive only; one all-element multi-focus transmit | lateral noise gain doubled; echo stronger |
| Speckle | Track point 10 mm in front of the focus | follows Pernot; the focus echo is not usable |
| Speckle | 100 acquisitions / s, 5 MHz sampling of 750 kHz | more accumulation; coarse peak estimate |
| Speckle | Per-breath re-zero from the arm log when scoring | favours the tracker |
| Speckle | Correlation window, lag range and peak interpolation are not stated in the papers | 8 periods, ±2 µs, three-point parabola chosen |

## Independent review of the re-creations

A separate reviewer read the four papers and the two implementations without the results.

- **Edge tracker:** faithful to Thomas II-B. Every published step is present, nothing added
  changes the output, no bug found. Open choices it lists: normalisation by the brightest row of
  each frame, whole-pixel shifts of the region of interest, a region 23 mm wide against about
  9 mm in the paper's figure, T = 0.5 against the paper's 0.25, and T chosen with the whole
  recording in view.
- **Speckle tracker:** the pipeline is faithful and the receive-only departure is implemented as
  described; no indexing, sign or unit bug found. The one place "nothing beyond the papers"
  cannot be met is the time-shift estimator, which the papers do not specify: the three-point
  parabola and the zero-padded correlation window together under-read sub-sample steps by 8–14 %
  (gain 0.86 at 0.05–0.2 samples, 0.96 at 1 sample), and the error accumulates. This accounts for
  part of the lateral under-reading reported above.
- **Correlation coefficients are sample-peak values.** A pure half-sample shift of identical
  signals returns 0.885, so the "correlation with home below 0.9" distances in the latency table
  are partly a sampling effect and cannot be held directly against Pernot's 0.9 benchmark.
- **Not covered by the review:** neither tracker was re-run on the data, and the reviewer did not
  check that the element table used for the transmit direction is in the same frame as
  `channels/xyz_m` (relevant to the y-sign question).

## Not checked

- The cause of the reversed y sign, the x sign, and whether the frame is mirrored or rotated.
- Why the speckle tracker under-reads lateral motion on speckle (0.65–0.85 instead of about 0.9).
- VPETS end-to-end latency; speckle transfer times are a division by a bulk rate, not measured.
- Why layout 12 x 3 is noisy; the second exp3 run was scored but not examined.
- Whether the between-breath raggedness of L2 in experiment 2 is arm settling.
- A pooled-curve crossing for experiment 1 (only the per-pass rule was used).
- Most figures were not opened one by one: 2 of 23 for experiment 1 by me (9 by the subagent),
  none of the speckle validation figures by me.
- `Image17.wmv` (10 identical breaths) was only sanity-checked, not analysed.
