# Exp 1 through-home sweeps, 15 Nov 2026: first look

A cursory analysis of the 13 phantom sweep runs in `/Volumes/T7/VPETS_invitro/exp1/15Nov26/`.
Not a pipeline. Scripts: `sweep_first_look.py` (floors, L2 against logged displacement, threshold
crossings, figures, `floors.csv`, `resolution.csv`, console copy in `run_output.txt`) and
`floor_outliers.py` (what the high floor pulses are). Figures in `figures/`.

## Summary

1. **The at-rest floor is two populations, and the second one sets the threshold.** With the arm
   still, 5 to 6 % of pulses score L2 = 0.10 to 0.13; the rest score 0.012 +- 0.0035 (L2 divided
   by reference energy). The high pulses are the same in all 13 runs: the receive channels of
   board index 11 (`channels/board`) arrive one sample (200 ns) early. Mean + k std over all
   pulses is therefore 0.08 to 0.09 (k = 3) and 0.12 to 0.15 (k = 5), about 4x what the normal
   pulses alone give (0.022 and 0.029).
2. **Axial resolution with the all-pulse threshold: about 75 um** (55 to 90 um over thresholds,
   directions and runs). With the normal pulses only it is about 25 to 35 um, which is at the
   limit of what the arm log can verify, so that number is arm-limited, not a sensor limit.
3. **Lateral y is about 0.3 mm (k = 3) to 0.4 mm (k = 5) and very repeatable. Lateral x is about
   0.1 mm but not repeatable pass to pass**, and the scatter is not explained by anything in the
   arm log.
4. **Rotation resolution cannot be read from these runs.** Upper bound about 0.1 deg. The L2
   minimum wanders +-0.08 deg about logged zero, and the logged fiducial path does not predict L2
   near home, so it cannot be used to subtract the translation confound.
5. **No rate or speed effect is visible.** 10 Hz and 100 Hz, and 5 mm/s and 1 mm/s, lie on the
   same axial curve. The 10 Hz runs step 100 um per pulse, which is coarser than the axial
   resolution, so they cannot show a small difference.

## Method in four lines

- L2 = boards' `live/score` / energy of the boards' reference waveform. Still sets (reference
  phase, end-of-run recording) are scored on the host from the stored waveforms the same way.
- Displacement = logged `arm_log/p_m` (array frame) minus its mean over the reference recording,
  interpolated to each pulse's arrival stamp `live/host_t`. Rotation: logged `rotvec` about the axis.
- Each of the 20 passes is split where the logged coordinate changes sign. Walking away from home,
  "leaves the floor" is the first point where L2 is above threshold for 2 pulses in a row,
  interpolated to the threshold. Reported: median and quartiles over the half passes.
- A half pass whose pulse nearest logged home is already above threshold is counted as "not at
  floor" and left out of the median.

## Floors (measured)

| | reference phase | end of run |
|---|---|---|
| all pulses, mean +- std | 0.016 to 0.020 +- 0.021 to 0.027 | 0.016 to 0.043 +- 0.020 to 0.033 |
| normal pulses only | 0.011 to 0.013 +- 0.0032 to 0.0041 | 0.012 to 0.036, same std |
| high pulses | 4.9 to 7 % (10 % in one 100-pulse set) | 3 to 11 % |

- The end-of-run floor differs from the reference floor by a shift of the normal population, not
  by its width, and the shift follows how far from home the arm came to rest: 28 um axial offset
  gives 0.029 (09:57), 66 um lateral x offset gives 0.036 (09:40), 16 um gives 0.012 (10:02).
- Using the end-of-run floor instead of the reference floor moves the axial result by 10 um or less.
- The high pulses: board 11 holds 45 % of the difference while carrying 3.7 % of the echo energy;
  shifting that board's 8 channels by -1 sample drops its residual from 1.3 to 0.2. The other 55 %
  is spread over all boards. They come singly, typically 10 to 15 pulses apart, rarely back to back
  (0 to 3 times per 1000). The cause was not investigated.

## Resolution estimates

Displacement at which L2 leaves the floor, outbound / inbound, median over half passes. Reference
phase floor. "all" = mean + k std over all still pulses; "normal" = the same without the high
pulses. Units um, rotation deg.

| motion | run | rate, speed | all, k=3 | all, k=5 | normal, k=5 | usable half passes (all k=5 / normal k=5) |
|---|---|---|---|---|---|---|
| axial | 09:21 | 100 Hz, 5 mm/s | 72 / 52 | 88 / 71 | 38 / 34 | 39 / 22 of 40 |
| axial | 09:35 | 100 Hz, 1 mm/s | 55 / 65 | 74 / 80 | 28 / 37 | 40 / 35 |
| axial | 09:57 | 100 Hz, 1 mm/s | 61 / 57 | 75 / 70 | 25 / 29 | 40 / 35 |
| axial | 09:59 | 10 Hz, 1 mm/s | 49 / 60 | 62 / 73 | 18 / 21 | 35 / 9 |
| lateral x | 09:38 | 100 Hz, 1 mm/s | 108 / 129 | 113 / 144 | 51 / 29 | 36 / 16 |
| lateral x | 10:02 | 100 Hz, 1 mm/s | 78 / 87 | 96 / 101 | 36 / 42 | 31 / 26 |
| lateral x | 10:05 | 10 Hz, 1 mm/s | 130 / 183 | 248 / 276 | none / 75 | 26 / 8 |
| lateral y | 09:40 | 100 Hz, 1 mm/s | 305 / 238 | 391 / 414 | 72 / 92 | 40 / 31 |
| lateral y | 10:08 | 100 Hz, 1 mm/s | 315 / 316 | 408 / 434 | 88 / 96 | 40 / 39 |
| lateral y | 10:11 | 10 Hz, 1 mm/s | 301 / 310 | 414 / 422 | 107 / 118 | 40 / 25 |
| rotation | 09:43 | 100 Hz, 2 deg/s | 0.096 / 0.061 | 0.103 / 0.088 | none | 28 / 4 |
| rotation | 10:14 | 100 Hz, 1 deg/s | too few passes | too few passes | none | 11 / 1 |
| rotation | 10:16 | 10 Hz, 1 deg/s | 0.18 / 0.15 | 0.22 / 0.18 | none | 26 / 1 |

Uncertainty (measured unless marked):

- Spread over half passes, quartiles about the median: axial +-10 um; lateral y +-15 um; lateral x
  -40 / +150 um. With about 20 half passes the statistical error of an axial median is 3 to 4 um.
- Distance between pulses: 10 um at 100 Hz and 1 mm/s, 50 um at 5 mm/s, 100 um at 10 Hz.
- Where the L2 minimum sits relative to logged home, pass to pass (std): axial 15 to 28 um,
  lateral y 30 to 42 um, lateral x 53 to 69 um, rotation 0.08 deg. The arm readout noise is 10 to
  15 um, so axial is close to readout noise and lateral x is well above it.
- Judgment: axial 75 +- 15 um for the all-pulse k = 5 threshold. The "normal" axial numbers
  (25 to 35 um) are the same size as the pass-to-pass wander of the minimum and are best read as
  "30 um or better, limited by the arm".
- Judgment: the 10 Hz "normal" numbers for axial and lateral x rest on 8 or 9 half passes and
  should be ignored.

Comparisons:

- 5 mm/s against 1 mm/s (axial, measured): outbound 88 against 74 to 75, inbound 71 against 70 to
  80. Equal within the 50 um pulse spacing of the fast run. The fast run's outbound-minus-inbound
  of 17 um, and its L2 minimum at +11 um on + passes and -24 um on - passes, would both follow
  from the arrival stamps lagging the arm log by about 3.5 +- 1.2 ms (judgment: a 3 sigma hint
  from one run). At 1 mm/s that is 3.5 um and does not matter.
- 10 Hz against 100 Hz (measured): axial and lateral y medians agree within 15 um; the binned
  curves overlap (`figures/overview_translation.png`). Lateral x at 10 Hz is worse, but lateral x
  does not repeat between passes at 100 Hz either.

## Lateral x and rotation: what is in the way

- Lateral x, within 0.1 mm of logged home: L2 ranges 0.02 to 0.3 between passes
  (`figures/run_1002_lateral_x_100Hz.png`). The logged axial motion there is 10 um rms, which is
  readout noise, and L2 does not follow it (rank correlation 0.1). So the arm log does not show
  the cause. Not investigated further; candidates are motion of the phantom relative to the tool,
  or arm position error in base X that the readout does not carry.
- Rotation: over the passes the logged fiducial moves 110 to 150 um rms, 74 to 96 um rms axially
  near zero angle. L2 near zero angle does not follow the logged fiducial displacement (rank
  correlation between -0.4 and +0.3, sign changing between runs; median L2 is lower at 60 to 200 um
  logged axial displacement than at 0 to 15 um in the 09:43 run). Either the logged fiducial path
  is not accurate at this level or it is not what moves the echoes. The fiducial is 166 mm from
  the tool point, so orientation readout noise is amplified into it (judgment, not checked).

## What would change the next runs

1. **Board 11 one-sample slip.** Largest effect on the result. It makes the mean + k std threshold
   4x higher than the normal pulses warrant. This needs a decision, not just a fix: (a) keep all
   pulses, resolution about 75 um axial; (b) floor from normal pulses plus the 2-in-a-row rule,
   about 30 um axial and arm-limited; (c) leave board 11's channels out of L2 (possible in
   analysis from `live/ch_vals`, but 55 % of the difference sits on other boards, so a high
   population at roughly half the size would remain). Finding and removing the slip at the source
   makes the choice unnecessary.
2. **Extent and speed.** +-3 mm spends most pulses where L2 is saturated: axial saturates
   by 0.5 mm, lateral by 1 to 2 mm. Only 330 to 500 of 12636 pulses fall within 0.1 mm of home.
   Suggested: axial +-0.5 mm, lateral +-1 mm, rotation +-0.5 deg, at 0.2 mm/s (0.2 deg/s). That
   gives 2 um per pulse at 100 Hz, lets the arm log be averaged over 100 ms without smearing
   (12 samples, 15 um -> about 4 um), and keeps a 20-pass run near 100 to 200 s.
3. **10 Hz runs.** At 1 mm/s the 100 um pulse spacing exceeds the axial resolution. Use 0.1 to
   0.2 mm/s at 10 Hz. Their still sets hold only 100 pulses (5 to 10 high ones), so the floor
   std is poorly known (0.026 to 0.029 against 0.021 to 0.026 at 100 Hz); 500 or more would match.
4. **Pulsing pauses.** Gaps longer than 2.5 periods at 100 Hz: 0 to 14 per run, 36 in the 10:02
   lateral x run, longest 415 ms (0.4 mm of travel at 1 mm/s). None at 10 Hz. They did not move
   the medians here, but at a slower sweep a pause at a crossing costs less travel, which is
   another reason for item 2.
5. **Lateral x.** One lateral x run at 0.2 mm/s would show whether the pass-to-pass scatter
   depends on speed. A few still holds at known x offsets (50, 100, 200 um, with the settle wait)
   would give the same curve without motion.
6. **Rotation.** These runs do not give a resolution. The logged fiducial path cannot be used to
   correct them. Unless the pivot can be made to hold the fiducial to about 20 um, rotation is
   best reported as an upper bound.
7. **Missing quantities.** The test phase stores no board timestamps, so the 3.5 ms stamp lag
   cannot be checked from the files. It stores no waveforms, so high pulses cannot be identified
   during motion except near home through `live/ch_vals`.

## Not checked

- Why board 11 slips, whether its transmit side slips too, and whether the 14 Nov free-field
  files show it.
- Any smoothing of the arm log; raw interpolated positions were used throughout.
- Distances measured from each pass's own L2 minimum instead of from logged home (would help
  lateral x and rotation, at the cost of a bias toward noise minima).
- `live/board_vals`, and per-channel behaviour beyond the board 11 finding.
- The existing `exp1_analysis.py` was not used or compared.
- Only the 2-in-a-row rule and k = 3, 5 were tried.

---

# Addendum: slow sweeps (10:47 to 10:59, 0.2 mm/s and 0.2 deg/s, live 100 Hz)

Four runs: axial +-0.5 mm, lateral x +-1 mm, lateral y +-1 mm, rotation +-0.5 deg. Same script;
`figures/`, `floors.csv`, `resolution.csv` and `run_output.txt` now cover all 17 runs. The pooled
numbers and the spectrum below are in `slow_sweep_compare_output.txt`; they came from a one-off
computation that is not saved as a script.

## Summary

1. **Axial is unchanged: about 70 um with the all-pulse k = 5 threshold, 20 to 30 um with normal
   pulses only.** Lateral y is unchanged at 0.4 mm.
2. **Lateral x was overstated in the first look.** At 0.2 mm/s every pass reaches the floor at
   home, and the all-pulse k = 5 threshold is crossed at 0.15 to 0.20 mm per pass, 0.35 mm on the
   pooled median (was 0.10 to 0.14 at 1 mm/s). Lateral x is now close to lateral y.
3. **The lateral x scatter is reduced, not gone.** Within 50 um of home the median fell from 0.044
   to 0.028 and the 90th percentile from 0.14 to 0.27 down to 0.093, but between 0.1 and 0.3 mm L2
   still spans 0.03 to 0.3 at one position (`figures/run_1050_lateral_x_100Hz.png`). The scatter
   is upward only, above a clean lower envelope.
4. **Rotation now reaches the floor at zero angle on every pass** (lowest L2 per crossing 0.010
   median, 0.016 worst; was 0.025 and 0.066). The resolution is still not clean: 0.10 / 0.15 deg
   per pass with quartiles 0.03 to 0.24 deg, 0.17 / 0.29 deg on the pooled median.
5. **The 2-in-a-row rule depends on sweep speed.** At 2 um per pulse there are five times as many
   chances to trip it, so the per-pass "normal pulses" numbers at 0.2 mm/s read low. The pooled
   median does not have this problem and is the fairer comparison across speeds.

## Resolution, slow against 1 mm/s

Reference-phase floor, outbound / inbound. "Per pass" = median over 20 half passes of the
2-in-a-row crossing. "Pooled" = where the median L2 over all passes, in 10 um (0.01 deg) bins,
first stays above threshold. Units um, rotation deg.

| motion | run, speed | all k=5, per pass | all k=5, pooled | normal k=5, per pass | normal k=5, pooled |
|---|---|---|---|---|---|
| axial | 10:47, 0.2 mm/s | 71 / 64 | 66 / 69 | 22 / 22 | 29 / 31 |
| axial | 09:35, 1 mm/s | 74 / 80 | 80 / 80 | 28 / 37 | 18 / 22 |
| axial | 09:57, 1 mm/s | 75 / 70 | 75 / 75 | 25 / 29 | 20 / 22 |
| lateral x | 10:50, 0.2 mm/s | 199 / 147 | 346 / 364 | 10 / 23 (25 of 40 passes) | not usable |
| lateral x | 09:38, 1 mm/s | 113 / 144 | 122 / 308 | 51 / 29 | not usable |
| lateral x | 10:02, 1 mm/s | 96 / 101 | 119 / 205 | 36 / 42 | not usable |
| lateral y | 10:54, 0.2 mm/s | 392 / 387 | 400 / 430 | 12 / 35 | 79 / 80 |
| lateral y | 09:40, 1 mm/s | 391 / 414 | 396 / 416 | 72 / 92 | 52 / 109 |
| lateral y | 10:08, 1 mm/s | 408 / 434 | 419 / 435 | 88 / 96 | 70 / 93 |
| rotation | 10:59, 0.2 deg/s | 0.096 / 0.152 | 0.165 / 0.285 | 0.010 / 0.017 (13 of 40) | not usable |
| rotation | 09:43, 2 deg/s | 0.103 / 0.088 | 0.151 / 0.062 | none | not usable |
| rotation | 10:14, 1 deg/s | too few passes | not usable | none | not usable |

"Not usable": the pooled median near home already sits at or above the normal-pulse threshold
(lateral x 0.028 against 0.026; rotation 0.047 against 0.031).

Judgment on what to quote: axial 70 +- 10 um (all pulses), 20 to 30 um (normal pulses, arm-limited
as before); lateral y 0.40 +- 0.03 mm (all), about 80 um (normal); lateral x 0.15 to 0.35 mm (all)
depending on whether the scatter is counted as signal; rotation 0.1 to 0.3 deg (all), same caveat.

## Other measured points

- Floors: unchanged. Normal pulses 0.011 to 0.013 +- 0.003 to 0.004; high pulses 5.2 to 7.2 % in
  the four reference sets, same board 11 signature (residual 1.3 to 1.4 unshifted, 0.21 to 0.24
  at -1 sample).
- Rest offset at the end, array frame (x, y, z) um: axial (-1, 0, 10), lateral x (7, -14, 3),
  lateral y (-1, 8, 17), rotation (-9, -9, -28). The end-of-run normal floor still rises with it:
  0.012, 0.012, 0.017, 0.032. Rotation's 0.032 is larger than a 28 um axial offset gave before
  (0.029), so a small orientation offset probably adds to it (judgment).
- Where the L2 minimum sits relative to logged home (std over passes): axial 21 um, lateral x
  39 um (was 53 to 69), lateral y 34 um, rotation 0.055 deg (was 0.08). Rotation shows a
  direction split: -0.033 deg on + passes, +0.043 deg on - passes. At 0.2 deg/s that is far too
  large to be a time lag.
- Rotation, logged fiducial during the passes: 41 um std, 274 um max. Bench observation confirmed.
  L2 at a given angle still spans a decade.
- Pulsing pauses (gaps over 25 ms): axial 4, 0.25 s lost; lateral x 36, 2.4 s lost, longest
  288 ms, arm-log gap up to 412 ms; lateral y 3, 1.08 s lost, one of 1005 ms with no arm-log gap
  over 37 ms; rotation 2, 0.10 s. At 0.2 mm/s the 1 s pause is 0.2 mm of travel on one pass.
- Scatter frequency: the L2 fluctuation near home is slow, mostly 1 to 5 Hz (rotation 4 to 6 Hz).
  That is the range a mechanical oscillation would occupy, but axial and lateral y show the same
  band, no single line stands out, and the method (128-pulse windows, 0.8 Hz resolution) is crude.
  It neither confirms nor rules out the phantom swinging on the rod.

## For the next runs

1. **Lateral x and rotation:** slower helped, and the scatter that remains is upward only. If it
   is the phantom oscillating, still holds at fixed offsets (with the settle wait) are the clean
   measurement: 100, 200, 300, 400 um in x; 0.1, 0.2, 0.3 deg. A few seconds of full waveforms at
   each would also show the oscillation directly.
2. **Extent:** +-1 mm lateral was right (threshold at 0.35 to 0.43 mm). Axial +-0.5 mm is more
   than enough; +-0.3 mm would double the passes per minute.
3. **Threshold rule:** if per-pass crossings are kept, the N-in-a-row count should scale with
   pulses per um, or the pooled median should be used. This is a choice for Joseph.
4. **Pauses:** the lateral x run again lost about 2.3 s over 36 pauses, as the 10:02 lateral x run
   did (36 pauses, 2.2 s). Two of three lateral x runs at 100 Hz show this and no other motion
   does, which may be worth a look on the bench side.

## Not checked (addendum)

- Whether the upward scatter is axial motion of the phantom; no waveforms exist in the test phase.
- The cause of the rotation direction split.
- 10 Hz at the slow speed (no such runs).

---

# Addendum 2: still holds (11:47 lateral x, 12:00 rotation, live 100 Hz)

Stepped `from_home` runs: offset holds of 15 s, each followed by a 15 s hold at home, 3 visits per
level in shuffled order, L2 only. Scripts: `holds_first_look.py` (finds holds from the planned
trajectory, reduces each to a row in `holds.csv`, figures `figures/holds_lateral_x.png` and
`figures/holds_rotation.png`, console copy `holds_output.txt`) and `holds_pose_fit.py`
(`holds_fit_output.txt`). Levels are the median L2 over the last 10 s of a hold; widths are
MAD-based, because about 5 % of pulses are the board 11 population.

## Summary

1. **With the phantom still, L2 is a smooth function of the logged pose.** For lateral x,
   L2 = 0.016 + 0.0098 x^2 + 0.189 z^2 + 0.035 x z (x lateral, z axial, both in units of 100 um)
   fits 44 holds with R2 0.96 and a residual of 0.011. x alone gives R2 0.81.
2. **The arm's axial error is what contaminates lateral x.** Axial is 19 times more sensitive per
   squared distance (4.4 times per distance): 100 um of lateral x reads like 23 um axial. The arm
   sat up to 48 um off axially during these holds. The x z cross term is also why +0.4 mm reads
   about twice -0.4 mm: the axial error was positive in almost every hold.
3. **Lateral x resolution from the holds: about 0.36 mm with the all-pulse k = 5 threshold, about
   0.1 mm with normal pulses only.** This agrees with the slow sweep's pooled 0.35 mm.
4. **Rotation resolution from the holds: about 0.24 deg (all pulses, k = 5), about 0.1 deg (normal
   pulses).** The translation confound is real and now measurable: adding the logged axial offset
   and its product with angle raises R2 from 0.83 to 0.96.
5. **The scatter in the sweeps is not reproduced when still.** Hold levels sit in the lower half
   of the slow sweep's band. The extra upward scatter during sweeps (L2 up to 0.3 at 0.1 to
   0.3 mm) is larger than the static pose errors can produce, so it belongs to motion.
6. **Holds are mostly steady, but not all, and home holds settle during the first 5 s.**

## Measured

| | lateral x run | rotation run |
|---|---|---|
| holds found | 49 (24 offset, 25 home) | 37 (18 offset, 19 home) |
| holds where L2 changed mid-hold (dropped from fits) | 5 | 3 |
| two halves of the used 10 s differ by more than 20 % | 7 | 5 |
| first 5 s / last 10 s, offset holds | 1.01 (1 hold above 1.5) | 1.00 (1 above 1.5) |
| first 5 s / last 10 s, home holds | 1.21 (10 of 25 above 1.5) | 1.49 (9 of 19 above 1.5) |
| MAD width within a hold, home / offset | 0.0075 / 0.0088 | 0.0051 / 0.0077 |
| MAD width at rest (reference phase) | 0.0033 | 0.0031 |
| L2 at home holds | 0.012 to 0.088 | 0.013 to 0.032 |
| logged landing error at home | x -81 to +72 um, z -34 to +43 um | fiducial x -26 to +63 um, z -22 to +17 um |
| logged error at offset holds | x up to 84 um from commanded, z -14 to +48 um | angle within 0.008 deg; fiducial x up to 100 um, z -41 to +43 um |
| same level, visit to visit | up to 1.35x | up to 1.8x |
| residual after the pose fit | 0.011 | 0.017 to 0.020 |
| pulsing lost (gaps over 25 ms) | 2.19 s | 1.45 s |

Fits (constant + terms; x, z per 100 um, angle per 0.1 deg):

| run | terms | R2 | residual | coefficients |
|---|---|---|---|---|
| lateral x | x^2 | 0.81 | 0.023 | 0.0089 |
| lateral x | x^2, z^2 | 0.85 | 0.021 | 0.0086, 0.171 |
| lateral x | x^2, z^2, x z | 0.96 | 0.011 | 0.0098, 0.189, 0.035 |
| rotation | angle^2 | 0.83 | 0.040 | 0.029 |
| rotation | angle^2, z^2, angle z | 0.96 | 0.020 | 0.022, 0.127, 0.085 |
| rotation | angle^2, x^2, z^2, angle x, angle z | 0.97 | 0.017 | 0.0175, 0.020, 0.196, 0.022, 0.076 |

- Cross-check: the fitted axial term predicts L2 = 0.11 at 70 um axial, where the axial sweeps
  crossed the all-pulse threshold (0.13) at 66 to 80 um.
- Home holds alone are fitted less well (lateral x run: R2 0.69 with x^2, y^2, z^2; residual
  0.011). At that level the logged pose explains part of L2, not all of it.

## How the resolution numbers were obtained (judgment)

- Lateral x, pure x from the 3-term fit: all-pulse k = 5 threshold of this run (0.145) is reached
  at 363 um; normal-pulse threshold (0.028) at about 110 um. The second number depends on the
  fitted constant (0.016 against a rest floor of 0.012), so read it as 0.10 to 0.15 mm.
- Rotation, pure angle: the angle^2 coefficient is 0.0175 to 0.029 depending on the terms
  included, which puts the all-pulse threshold (0.136) at 0.20 to 0.26 deg. The three -0.1 deg
  holds, which had small fiducial offsets, read 0.027 to 0.030 against a normal-pulse threshold
  of 0.027, hence about 0.1 deg.
- The +0.3 deg against -0.3 deg difference (0.35 against 0.16): all three +0.3 deg holds landed
  at the same fiducial offset (x 41 to 66 um, z 38 to 43 um), so the fit assigns the difference
  to the cross terms, but a real asymmetry in angle cannot be separated from it with these holds.

## What this says about the earlier findings

- Lateral x scatter in the 1 mm/s sweeps: motion-related. Still holds repeat to 0.011 once the
  logged pose is accounted for.
- Lateral x asymmetry and hold-to-hold differences: the arm's axial error, through z^2 and x z.
- Rotation confound: confirmed and of the expected size. 40 um of axial fiducial offset at
  0.3 deg roughly doubles L2.
- Bench note "the first 5 s read like the last 10 s": true for offset holds, not for home holds.
- Bench note "one -0.2 deg hold is disturbed": confirmed (L2 0.71, 47 % of pulses far above the
  median); the logged angle std in that hold is 0.006 deg against 0.0018 deg normally, so the arm
  moved. Two more rotation holds show the same signature.

## For the next runs

1. **Do not group holds by commanded level.** Everything in this write-up already uses the logged
   pose. The caution is for anything that tabulates by the `levels` / `order` labels in
   `trajectory_meta`: the arm sat up to 84 um from those, so one nominal level mixes holds that
   were really, for example, 200 and 284 um out. Most of the visit-to-visit spread at one level
   (up to 1.35x) is that.
2. **A small x-z grid of holds would pin the quadratic form directly**, for example x at 0, +-0.2,
   +-0.4 mm with deliberate axial offsets of 0, +-30, +-60 um. That separates lateral sensitivity
   from the arm's axial error instead of relying on where the arm happened to land. The same for
   rotation: each angle at two or three deliberate axial offsets. This is a design choice.
3. **Keep the 5 s skip**, and for home holds consider a longer one: half of them were still
   higher in the first 5 s.
4. **Holds with a mid-hold change (8 of 86) should be detected and dropped**, as done here.

## Not checked (addendum 2)

- Why home holds settle and offset holds do not.
- Whether the residual at home (0.011) is unlogged pose error or something else.
- Higher-order terms; the quadratic form is only expected to hold for small offsets, and L2
  reaches 0.3 here.
- y terms beyond the home-only fit; the 8 dropped holds individually.

---

# Run summary: all 19 runs and the headline resolution of each

All runs 15 Nov 2026, live mode, liver array, 60 V / 5 A, with a still reference and an
end-of-run still recording (full waveforms) around an L2-only test phase.

Headline resolution = logged displacement where L2 leaves the reference-phase floor at
mean + 5 std, outbound / inbound. "All" uses every still pulse; "normal" leaves out the roughly
5 % board 11 slip pulses. Units um, rotation deg.

| time | motion | type | rate | speed | extent | all pulses | normal pulses | note |
|---|---|---|---|---|---|---|---|---|
| 09:21 | axial | sweep | 100 Hz | 5 mm/s | +-3 mm | 88 / 71 | 38 / 34 | 50 um between pulses |
| 09:35 | axial | sweep | 100 Hz | 1 mm/s | +-3 mm | 74 / 80 | 28 / 37 | |
| 09:57 | axial | sweep | 100 Hz | 1 mm/s | +-3 mm | 75 / 70 | 25 / 29 | |
| 09:59 | axial | sweep | 10 Hz | 1 mm/s | +-3 mm | 62 / 73 | too few passes | 100 um between pulses |
| 10:47 | axial | sweep | 100 Hz | 0.2 mm/s | +-0.5 mm | 71 / 64 | 29 / 31 (pooled) | |
| 09:38 | lateral x | sweep | 100 Hz | 1 mm/s | +-3 mm | 113 / 144 | not reliable | reads low: motion scatter trips the threshold |
| 10:02 | lateral x | sweep | 100 Hz | 1 mm/s | +-3 mm | 96 / 101 | not reliable | same; 2.2 s of pulsing lost |
| 10:05 | lateral x | sweep | 10 Hz | 1 mm/s | +-3 mm | 248 / 276 | too few passes | half the passes never at floor |
| 10:50 | lateral x | sweep | 100 Hz | 0.2 mm/s | +-1 mm | 199 / 147; 346 / 364 pooled | not usable | scatter reduced, not gone |
| 11:47 | lateral x | still holds | 100 Hz | n/a | +-0.1 to +-0.4 mm | about 360 | 100 to 150 | from the pose fit; 49 holds |
| 09:40 | lateral y | sweep | 100 Hz | 1 mm/s | +-3 mm | 391 / 414 | 72 / 92 | |
| 10:08 | lateral y | sweep | 100 Hz | 1 mm/s | +-3 mm | 408 / 434 | 88 / 96 | |
| 10:11 | lateral y | sweep | 10 Hz | 1 mm/s | +-3 mm | 414 / 422 | 107 / 118 | |
| 10:54 | lateral y | sweep | 100 Hz | 0.2 mm/s | +-1 mm | 392 / 387 | 79 / 80 (pooled) | one 1.0 s pulsing pause |
| 09:43 | rotation | sweep | 100 Hz | 2 deg/s | +-2 deg | 0.103 / 0.088 | none | 12 of 40 half passes never at floor |
| 10:14 | rotation | sweep | 100 Hz | 1 deg/s | +-2 deg | too few passes | none | not usable |
| 10:16 | rotation | sweep | 10 Hz | 1 deg/s | +-2 deg | 0.22 / 0.18 | none | 14 of 40 half passes never at floor |
| 10:59 | rotation | sweep | 100 Hz | 0.2 deg/s | +-0.5 deg | 0.096 / 0.152; 0.165 / 0.285 pooled | not usable | reaches floor every pass; wide scatter |
| 12:00 | rotation | still holds | 100 Hz | n/a | +-0.1 to +-0.3 deg | 0.20 to 0.26 | about 0.1 | from the pose fit; 37 holds |

- Sweep numbers are the median over half passes of the per-pass crossing, except where marked
  "pooled" (crossing of the median curve over all passes). The 0.2 mm/s runs carry the pooled
  normal-pulse number because the per-pass rule reads low at 2 um per pulse.
- Hold numbers come from the fitted pure-x or pure-angle term: a reading of a fit, not a direct
  crossing.
- Judgment, what to quote per motion: axial about 70 um (all), 20 to 30 um (normal, arm-limited);
  lateral x about 0.36 mm (all), 0.10 to 0.15 mm (normal); lateral y about 0.40 mm (all), about
  80 um (normal); rotation 0.20 to 0.26 deg (all), about 0.1 deg (normal).
