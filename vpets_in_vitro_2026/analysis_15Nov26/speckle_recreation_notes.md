# Re-creation of the Pernot / Marquet speckle-tracking motion estimator

Code: `common/speckle.py`, last section "PAPER-FAITHFUL RE-CREATION" (`paper_*` functions).
Validation: `analysis_15Nov26/speckle_validate.py` -> `speckle_validate_output.txt`, `figures/speckle/`.
Latency: `analysis_15Nov26/speckle_latency.py` -> `speckle_latency.csv`, `speckle_latency_output.txt`.
Data: the two exp2 (breathing loop) and two exp3 (cone pivot) full-waveform runs of 15 Nov 2026.

Papers:

- **P04** Pernot, Tanter, Fink 2004, Ultrasound Med. Biol. 30(9) 1239-1249.
- **M06** Marquet, Pernot, Aubry, Tanter, Montaldo, Fink 2006, Proc. 28th IEEE EMBS, 688-691 (in vivo).
- **M11** Marquet, Aubry, Pernot, Fink, Tanter 2011, Phys. Med. Biol. 56 7061-7080.

## 0. Short version

The estimator is implemented as the papers describe it and nothing more. On this data it does
**not** follow the motion:

- array z (along the array axis) is followed to about 5 % at the far end of every breath, when no
  board-11 slip hits;
- array y comes out with the **opposite sign and 0.37 of the size**, cleanly and repeatably over
  all 30 breaths of the two runs (slope of estimated on logged step -0.40 / -0.39);
- array x is not followed (slope -0.07) and takes ~1 mm jumps on board-11 slip pulses that do not
  come back;
- the error passes 1 mm within the first quarter second (slip) or at the first breath (2.2 s).

This is a systematic error of the lateral rows, not noise: the correlation coefficient stays
around 0.96 and the y trace is smooth. It is not caused by the sub-aperture choice (3 to 12
sub-apertures, 1 to 19 elements all show it; so does a triangulation on ~200 single channels).
The cause is not established (section 5).

## 1. What each paper specifies

| Item | P04 | M06 | M11 |
|---|---|---|---|
| Array | 200 elements, 8 mm, 900 kHz, 120 mm radius ("Motion tracking/HIFU transducer setup") | same array (II.B) | 300 elements, 8 mm, 1 MHz, 140 mm radius (2.1) |
| Sub-aperture count | N >= 3; N = 4 used (Fig. 4) | 4 (Fig. 3) | 4 (2.3, "N = 4") |
| Sub-aperture size | 7 elements: "one central element surrounded by six", about 25 mm; "the diameter could be easily increased by adding more elements" | transmit: 7 elements, ~25 mm; **receive: the centre element only** (II.B) | "a group of four transducers" (2.3) |
| Placement | "the angles between the beam axis of each subaperture were maximised"; mean distance between neighbouring centres 94 mm (Simulations) | "chosen in order to maximize the steering angles" | not stated |
| Transmit | each sub-aperture in turn, pulse focused at the common point; in the liver runs that point is 10 mm in front of the geometric focus | "an ultrasonic pulse is focused by one transducer at a predetermined location" | "a converging ultrasonic pulse wave was emitted from each sub-aperture" |
| Receive beamforming | same sub-aperture; "classical sum-and-delay processing" to a receive focus | single element, none | same sub-aperture; not described further |
| Correlation window (place, length) | **not stated** | **not stated** | **not stated** |
| Time-shift estimate | "a 1-D cross-correlation algorithm enables us to estimate the time-shift"; no formula, no sampling rate, no interpolation | "a 1-D cross-correlation is performed on the two consecutive signals" | "1D cross correlation on two consecutive signals" |
| Successive or fixed reference | successive: at t + dt "N new signals are recorded and cross-correlated with the previous ones" (Fig. 2) | successive; "the 3D displacements vector was calculated and added to the initial position" (II.C) | "the vector d between two consecutive acquisitions" (2.3) |
| Correlation coefficient | "a good index of confidence"; reported (Fig. 8: above 0.9 below 40 mm/s); **no gating or rejection on it** | not used | not used |
| Inversion | t_i = 2 (a_i . d)/c (eq. 1); t = (2/c) A d (eq. 2); SVD pseudo-inverse d = (c/2) V diag(1/w) U^T t (eq. 3), "computed once" | same eqs. 1-3 | same model, solved as the least-squares normal equations (eqs. 3-6) |
| Repetition rate | 20 Hz (phantom), 10 Hz (liver); "typical repetition rate of 10 to 50 Hz"; 200 Hz possible | Fig. 4: 8 ms + 42 ms cycle; "10-50 Hz" | 100 ms between acquisitions (2.3) |
| Timing | "The whole process lasted about 5 ms, including the cross-correlations and the vector displacement estimation"; limited by "the low band width of the connection between our electronics and the computer" | transmit-receive "approximately 200 us for each sub-aperture"; "ISA bus transmission duration (about 3 ms)"; "displacement estimation duration (less than 1 ms)"; total "less than 5 ms", 200 Hz; phase delays "approximately 3 ms" | "The 3D movement of the targeted organ was calculated during the first 20 ms" of a 100 ms cycle; phase laws 10 ms; HIFU 70 ms (2.6, Fig. 5) |
| Reported accuracy | 1-6 % of displacement below 40 mm/s at 20 Hz (Fig. 8); simulated end error 1.15 mm after a 10 s path | none | mean error 0.02-0.09 mm, max 0.4 mm per axis (Table 2) |

What the later papers add to P04: **nothing in the algorithm.** M06 states explicitly that steps
are accumulated, reduces the receive to one element because of the bus, and gives the only
timing breakdown. M11 changes the sub-aperture to 4 elements and writes the same least squares as
normal equations. No paper adds windowing, interpolation, quality gating, weighting, keyframes
or a fixed reference.

## 2. Implementation and where each choice comes from

Functions (all in `common/speckle.py`):

```python
paper_subapertures(xyz_m, n_sub, n_el, working=None, focus_m=zeros(3), allow_overlap=False) -> list[ndarray]
paper_tx_vector(tx_xyz_m, focus_m=zeros(3)) -> ndarray (3,)
paper_sensitivity(xyz_m, subs, c_m_s, focus_m=zeros(3), tx_vec=None) -> (A (n_sub,3) s/m, pinv (3,n_sub) m/s, axes (n_sub,3))
paper_beamform(wfs, xyz_m, subs, fs_hz, c_m_s, focus_m=zeros(3)) -> rf (n_pls, n_sub, n_sample) float32
paper_time_shifts(rf, i0, n_win, max_lag, interp="parabolic") -> (shift in samples (n_pls,n_sub), rho (n_pls,n_sub))
paper_track_rf(rf, fs_hz, t_rx_start_s, A_s_m, pinv_m_s, gate_centre_s, gate_len_s, max_lag_s, interp) -> PaperTrack
paper_track(wfs, xyz_m, fs_hz, t_rx_start_s, c_m_s, subs, gate_centre_s, gate_len_s=8/f0, max_lag_s=2e-6,
            interp="parabolic", focus_m=zeros(3), tx_vec=None) -> PaperTrack
PaperTrack: d_m (n_pls,3), step_m (n_pls,3), tau_s (n_pls,n_sub), rho (n_pls,n_sub), A_s_m, pinv_m_s, gate
```

| Step | What the code does | Source |
|---|---|---|
| Sub-apertures | centre element + its `n_el - 1` nearest working neighbours; `n_sub` disjoint clusters by farthest-point selection on the angle between beam axes | criterion P04; **algorithm is mine** (I1) |
| Receive focus | each channel advanced by its extra path to the focus (whole samples), equal-weight sum. On this array every element is 142 mm from the focus, so it is a plain sum | P04 "sum-and-delay" |
| Time shift | cross-correlation of the two gated segments, normalised; lag of the maximum | P04/M06/M11; **form, window, lag range and peak refinement are mine** (I2-I5) |
| Reference | always the previous pulse | P04 Fig. 2, M06, M11 |
| Inversion | SVD pseudo-inverse of A, computed once, one matrix product per pulse | P04 eq. 3 |
| Accumulation | running sum of the steps | M06 II.C |
| Confidence | correlation coefficient returned, never used | P04 |
| Not done | no filtering, apodisation, rejection, weighting, keyframe, prediction, cycle-hop repair, lag correction | none of the papers has them |

Nothing from the older code in the file is reused: its "faithful" mode applies a band-pass, its
own gates and a +-1.5 period search, none of which is in the papers.

## 3. Interpretations (choices the papers leave open)

- **I1 Sub-aperture placement rule.** Candidate centres are working elements whose cluster is
  compact (farthest member within 1.15 x the median of that distance), which drops rim elements
  whose neighbours all lie on one side; then farthest-point selection on the beam-axis angle.
  4 x 7 lands on the two x ends and the two y ends, just inside the rim, as in P04 Fig. 4. Without
  the compactness rule the clusters were half-discs 57 mm across instead of 43 mm.
  12 x 13 and 12 x 19 do not fit as disjoint clusters on 223 working channels; the latency table
  lets those two share elements (flagged in the CSV).
- **I2 Form of the cross-correlation.** Both pulses are cut to the same window; the correlation
  of the two segments is normalised by their norms. Chosen because it is exactly symmetric for
  identical inputs. The other plain reading (fixed reference window slid along the current record)
  was implemented first and rejected: with the bright echo at the edge of the window it returned
  a constant non-zero interpolated shift at rest and the estimate drifted 1.5 mm/s with the arm
  still.
- **I3 Peak location.** Three-point parabola through the maximum (default); "none" (sample lag)
  is a parameter and is run as a variant. Neither is in the papers. At 5 MHz sampling one sample
  is 0.12 mm of two-way path, so the sample peak returns exactly zero for any step below about
  half of that: at 100 pulses/s it sees nothing below ~6 mm/s. The parabola has a known bias: for
  a carrier at 6.7 samples per period it underestimates sub-sample shifts by 0.925; measured
  here 0.88 on synthetic records and 0.85-0.92 on real still-phase lines (default gate), 0.6-0.9
  with the speckle-only gate. This is left in; it is a property of the plain estimator on this
  sampling, and the papers' sampling rate is unknown.
- **I4 Correlation window.** 8 periods (10.67 us, about 8 mm of two-way path): "a few
  wavelengths" (P04 Results is the only hint). A 20 us window is run as a variant; it changes
  nothing of substance.
- **I5 Lag search range.** +-2 us (the largest logged step, 0.3 mm, is 0.4 us); +-4.4 us for the
  10 Hz variant (3 mm steps). No restriction to one period: the maximum is taken over the whole
  range, so cycle hops are possible, as in the papers.
- **I6 Repetition rate.** The data is 100 pulses/s. The tracker is run at 100 Hz, and at 10 Hz
  (every 10th pulse, the papers' liver rate) as a variant.
- **I7 Beam axis.** Normalised mean of the element unit vectors of the sub-aperture (P04's a_i is
  a unit vector).
- **I8 Working channels.** A stored channel is used if the RMS of its still-phase mean record
  (170-197 us) is at least 0.25 x the median channel. 15 of 238 fail (noise ~1 count against ~5).
  The papers do not discuss dead elements; the task required restricting to working ones.
- **I9 Sound speed.** 1482 m/s (`config.SOUND_SPEED_M_S`, water). The phantom's speed is not
  measured; an error scales the estimate, it cannot change a sign.

## 4. Departures forced by the data

**D1 Receive-only sub-apertures (the big one).** Every pulse is one transmit from all 238
working transmit elements, in 8 interleaved groups focused at 8 points within +-11 mm of the
geometric focus. Sub-apertures exist only on receive.

Sensitivity vector. For a scatterer displaced by d, the receive path to sub-aperture i changes
by a_i . d (a_i from element to focus). The transmit path is not the sub-aperture's own. Each
transmit element e adds a path change u_e . d; the coherent field of a focused aperture advances
near its focus along the mean of the u_e, so

    tau_i = (a_tx + a_i) . d / c,    a_tx = mean over firing elements of u_e = (-0.015, 0.010, 0.809)

(`paper_tx_vector`; the papers' case is a_tx = a_i). Approximations: (1) one a_tx for all 8
groups, taken toward the origin; their foci are within 11 mm of it at 142 mm, so the group means
differ by a few degrees at most; (2) the field at the tracked scatterers is treated as locally
plane along a_tx, which holds inside a group's focal spot and not between the spots, where the
field is a sum of element pulses arriving over several microseconds.

Consequences, relative to the papers:

- *Hurts conditioning.* a_tx is common to every row, so it adds to the axial sensitivity and
  nothing to the lateral one, while halving the lateral part of each row: cond(A) 4.6 instead of
  2.3 for 4 x 7, and the lateral noise gain doubles (x 0.93, y 1.47 per unit c sigma_tau against
  0.46, 0.74). Axial is unchanged (0.32).
- *Changes what decorrelates the echo.* In the papers the two-way beam of the sub-aperture sets
  the region whose scatterers contribute. Here the transmit is the full aperture (focal spots of
  about 2 mm), so the echo changes over a distance set by the transmit, not by the receive
  sub-aperture: the measured decorrelation length does not depend on the sub-aperture size at all
  (section 6c).
- *Helps signal-to-noise*: 238 elements transmit instead of 7.
- *Helps latency in principle*: one transmit serves every sub-aperture. The latency table still
  uses the papers' sequence (one event per sub-aperture), as required.

**D2 The focus is at the end of the record.** The receive window is 120-200 us. The bright echo
of the fiducial starts 197.6 us into the record, not at 2R/c = 191.6 us; its arrival-time pattern
across channels puts it within 0.4 mm of the geometric focus, so the 6 us is a system delay. A
window centred on the focus does not fit. Default gate: the last 10.67 us of the record
(189.3-200 us): about 6 mm of phantom in front of the focus plus the first 2.4 us of the
fiducial echo. Variant: a gate ending at 197.0 us (speckle only at home). Judgement: neutral to
the method in principle (P04 itself tracks 10 mm in front of the focus), but the truncated bright
echo makes the default gate sensitive to the board-11 slip.

**D3 5 MHz sampling of a 750 kHz echo** (6.7 samples per period). See I3. Hurts.

**D4 100 pulses/s instead of 10-20.** Ten times more steps to accumulate; any per-step bias or
noise integrates ten times faster. Hurts a method that sums successive steps; helps decorrelation
(steps of at most 0.3 mm).

**D5 Board-11 one-sample slip (11-15 % of pulses flagged).** Left in. See section 6.

## 5. Check of the sensitivity model against the data

Model-free check (`sensitivity_check`): for 36 sub-apertures, fit tau_i = s_i . (logged step) in
the two directions the loop excites, then fit the s_i against the receive axes a_i. The model
says the receive-axis term equals the logged direction.

| | logged direction | receive-axis term found (run 1 / run 2) | transmit term found | model transmit term |
|---|---|---|---|---|
| major axis of the loop | (-0.25, -0.93, 0.27) | (0.03, 0.42, 0.42) / (0.03, 0.41, 0.39) | +0.07 / +0.08 | +0.22 |
| minor axis | (-0.07, -0.27, -0.96) | (0.02, -0.14, -0.70) / (0.03, -0.15, -0.74) | -0.14 / -0.12 | -0.78 |

- The z part of the receive term is roughly right; the split between it and the transmit term
  is poorly conditioned in this fit (they are nearly collinear), and the track itself shows the
  total axial sensitivity is right (z followed to ~5 %).
- The **y part has the wrong sign and under half the size** (+0.42 where -0.93 is expected);
  the x part is absent (0.03 where -0.25 is expected).
- The response grows with step size: steps of 20-60 um show almost none of it, steps of
  200-400 um the most.
- The same pattern appears without any sub-aperture: fitting the per-channel shifts of the bright
  echo on ~200 single channels over the first 2.5 mm of a breath gives y = -0.25 x logged, x =
  +0.2 x logged (scratch check, not in the script).

So the model matches the data along z and **fails laterally**. Candidate causes, none verified:

1. *The logged array-frame y is mirrored relative to the element coordinates.* The element Y
   column of `liverArrayConfig.csv` was negated on 2026-10-16 (sukesChip `claude-docs/arrays/liver.md`),
   and the calibration's axes are "stated", not measured. This would explain the sign. It does
   not explain the size (0.37 instead of 1) or the missing x.
2. *Most of the echo energy in the gate is specular* (surfaces parallel to the array face: the
   fiducial, layers of the phantom). A plane sliding in its own plane gives no time shift, a
   plane moving along z gives the full one: axial gain 1, lateral gain well below 1, which is what
   is seen. Speculation; the phantom's construction was not checked.
3. *The multi-focus full-aperture transmit.* Between the 2 mm focal spots the transmit is not a
   plane wave and approximation (2) fails. My expectation is that this decorrelates the echo
   rather than reverses a sign, so I rate it below 1 and 2.

A raw-mode run with a pure array-y move of 1-2 mm would separate 1 from 2 in a minute of data.
None of the 15 Nov runs with waveforms is a pure lateral move.

## 6. Validation results

**(a) Synthetic** (records shifted through the tracker's own model, with per-element delays;
self-consistency only): parabolic peak recovers the path with gain 0.88 at slow speed (47 um
steps) and 0.95-0.99 at 8x the speed; sample peak returns zero at slow speed. 4 x 19 is worse
(gain 0.77-0.84): its elements' delays differ by more than the 7-element cluster's.

**(b) Tracks**, 4 x 7, 100 Hz, parabolic peak, default gate; logged motion read at the pulse
times with no lag.

| | exp2 142820 | exp2 143404 | exp3 144756 |
|---|---|---|---|
| RMS error x, y, z (mm), whole phase | 5.5, 11.4, 1.0 | 5.0, 10.8, 0.7 | 6.0, 1.2, 1.4 |
| RMS error, first breath / first 10 s (mm) | 1.8, 6.4, 0.3 | 3.3, 6.0, 0.8 | 3.6, 0.3, 1.0 |
| \|error\| first above 1 mm | 0.04 s (slip jump in x) | 0.23 s (slip jump) | 0.14 s (slip jump) |
| slope of estimated on logged step, x y z | -0.07, -0.40, 0.78 | -0.07, -0.39, 0.77 | - |
| mean correlation coefficient; below 0.9 | 0.959; 10.9 % | 0.961; 10.1 % | 0.974; 4.7 % |

Logged motion in exp3 at the gate centre is under 0.5 mm peak to peak, so there the estimate is
mostly drift and slip jumps.

Other configurations (exp2 142820; RMS error x, y, z mm; first loss):

| config | RMS error | lost at | note |
|---|---|---|---|
| 4 x 7 sample peak | 5.3, 23.2, 7.8 | 0.04 s | misses all slow motion |
| 4 x 7 at 10 Hz | 26.7, 59.4, 4.3 | 2.2 s | correlation 0.86, 46 % of values below 0.9: cycle hops |
| 4 x 7 speckle-only gate | 17.8, 31.8, 8.4 | 2.1 s | no slip jumps at rest, but worse in motion |
| 4 x 7, 20 us gate | 5.5, 14.4, 0.5 | 0.04 s | same as default |
| 4 x 1 (M06 receive) | 1.6, 8.0, 6.6 | 2.2 s | no board-11 channel; z drifts |
| 4 x 19 | 3.3, 11.8, 1.1 | 2.2 s | no board-11 channel |
| 3 x 7 | 5.6, 10.6, 2.8 | 0.04 s | |
| 8 x 7 | 6.1, 13.7, 1.7 | 0.7 s | |
| 12 x 7 | 4.2, 11.8, 2.3 | 0.7 s | |

No configuration follows x or y. More or larger sub-apertures do not help, because the error is
systematic.

**Noise at rest** (10 s still phase; per-pulse step std, um):

| config | all steps x, y, z | steps not touching a slip pulse | accumulated position std over 10 s | end - start over 10 s |
|---|---|---|---|---|
| 4 x 7 | 205, 35, 44 | 27, 35, 10 | 1406, 53, 303 | -1109, 48, -290 |
| 4 x 7 speckle-only gate | 16, 25, 6 | 13, 25, 6 | 23, 23, 7 | -58, 48, 19 |
| 4 x 1 | 22, 46, 9 | 21, 42, 9 | 16, 33, 7 | -2, -29, -10 |
| 4 x 19 | 29, 38, 10 | 25, 37, 9 | 32, 28, 9 | 33, 2, -18 |
| 8 x 7 | 124, 68, 23 | 26, 44, 8 | 903, 242, 163 | -701, 230, -156 |
| 12 x 7 | 92, 50, 18 | 20, 34, 8 | 677, 88, 125 | -522, 40, -116 |

(run 142820; the other runs agree within ~20 % except for the slip-driven columns.) For a
motion-onset threshold use the slip-free step noise: about **27, 35, 10 um per pulse (x, y, z)**
for 4 x 7. The sample-peak variant reads exactly zero on slip-free steps at rest, by
quantisation.

**Board-11 slip.** One of the 4 x 7 sub-apertures holds one board-11 channel, and that channel
carries a large share of that sub-aperture's fiducial echo. On a slip pulse the summed line moves
by a large fraction of a sample: step RMS 484 um on slip-affected steps against 45 um on the
others. Because steps are summed and the slip-in and slip-out steps are not equal and opposite
after peak-picking, each slip leaves a residue: x walks off by ~1.1 mm in 10 s **with the arm
still** (3.4 mm in exp3 144756). Configurations with no board-11 channel (4 x 1, 4 x 19, 4 x 3) and
the speckle-only gate do not show it. The artefact therefore does not affect this method
"equally": an accumulating tracker turns every slip into a permanent offset.

**(c) Decorrelation against the home echo** (default gate, best of lags -45..+5 samples, median
over 4 sub-apertures; exp2 142820 / 143404):

| elements | diameter (mm) | calculated -6 dB width, one-way (mm) | logged distance where the correlation first falls below 0.9 |
|---|---|---|---|
| 1 | 12.1 | 32.7 | 0.5-0.6 mm / 0.5-0.6 mm |
| 3 | 36.2 | 10.9 | 0.5-0.6 / 0.4-0.5 |
| 7 | 42.8 | 9.2 | 0.8-0.9 / 0.7-0.8 |
| 13 | 62.7 | 6.3 | 0.4-0.5 / 0.5-0.6 |
| 19 | 82.0 | 4.8 | 0.5-0.6 / 0.4-0.5 |

The correlation falls below 0.9 at **0.4 to 0.9 mm from home for every sub-aperture size, with no trend in size**, and
then sits on a floor of 0.65-0.85 out to 6 mm (the floor is partly the maximum over 51 lags of a
narrow-band signal, so it should not be read as real similarity). The calculated focal width of
the receive sub-aperture (4.8 to 33 mm) does **not** predict it: on this data the receptive field
is set by the full-aperture transmit and the bright reflector, not by the sub-aperture. The
receptive-field column of the latency table is therefore the papers' quantity (what a
sub-aperture transmitting and receiving by itself would have), not something these runs confirm.
Between successive pulses the correlation is 0.995 for steps under 50 um and 0.92 at 300-350 um,
again the same for every size.

## 7. Lag between the pulse time base and the arm log

L defined by: arm-clock time of a pulse = (`host_t_after` + board_t of channel 0) + L. Measured
with 4 x 7, 100 Hz, parabolic peak, default gate; uncertainty = standard error over 15 blocks.
Reported only; nothing in the tracker or in the comparisons uses it.

| run | from z steps (the axis the tracker follows) | from y steps (sign-reversed, \|correlation\| maximised) | from magnitude measures |
|---|---|---|---|
| exp2 142820 | +8.5 +- 5.7 ms (whole phase +21.8; correlation +0.68) | -21.9 +- 2.7 ms (whole -24.1; correlation -0.66) | shift magnitude vs speed -112 +- 12; decorrelation vs speed^2 -93 +- 5 |
| exp2 143404 | -13.1 +- 6.3 ms (whole -10.3; +0.64) | -22.6 +- 5.1 ms (whole -5.2; -0.55) | -103 +- 7; -91 +- 5 |
| exp3 144756 | not determined (\|correlation\| <= 0.04; blocks -11 +- 20) | not determined | not determined |
| exp3 145013 | not determined (\|correlation\| <= 0.06; blocks +18 +- 24) | not determined | not determined |

x gives no usable peak in any run (correlation -0.04).

Reading: the signed estimates for exp2 lie between about -25 and +10 ms and disagree with each
other by more than their block errors; with the earlier (rim) sub-aperture layout the same
measurement gave y +3.0 +- 3.3 / -3.0 +- 4.0 ms and z +8.3 +- 5.6 / +1.0 +- 7.4 ms. So the
statistical errors understate the uncertainty; a fair statement is **L = -10 +- 20 ms for both
exp2 runs**, and **no measurement for exp3**. The magnitude-based measures (-90 to -110 ms) are
discounted: the decorrelation per unit step depends on where the phantom is (largest near home,
where the fiducial is in the transmit focus), which skews them toward the start of each
excursion. That explanation is plausible, not tested, so a lag near -100 ms is not excluded by
this analysis.

## 8. Latency

`speckle_latency.csv` holds all 25 configurations. Compute is single-threaded numpy on this
machine, per estimate, median of 300 pulses. Selected rows:

| n_sub x n_el | beamform (us) | cross-corr (us) | inversion (us) | compute total (us) | transmit events | acquisition (us) | RF bytes | transfer at bulk rate (us) | -6 dB width one-way / two-way (mm) |
|---|---|---|---|---|---|---|---|---|---|
| 3 x 1 | 25 | 62 | 1.2 | 88 | 3 | 600 | 2 400 | 65 | 32.7 / 23.7 |
| 4 x 1 | 32 | 63 | 1.2 | 96 | 4 | 800 | 3 200 | 86 | 32.7 / 23.7 |
| 4 x 7 | 38 | 63 | 1.2 | 102 | 4 | 800 | 22 400 | 605 | 9.2 / 6.7 |
| 4 x 19 | 49 | 63 | 1.2 | 113 | 4 | 800 | 60 800 | 1 643 | 4.8 / 3.5 |
| 8 x 7 | 74 | 67 | 1.2 | 143 | 8 | 1 600 | 44 800 | 1 211 | 9.1 / 6.6 |
| 12 x 7 | 110 | 72 | 1.2 | 184 | 12 | 2 400 | 67 200 | 1 816 | 9.1 / 6.6 |
| 12 x 19 | 137 | 73 | 1.2 | 210 | 12 | 2 400 | 182 400 | 4 930 | 5.0 / 3.6 (clusters overlap) |

- Acquisition = n_sub x 200 us (fire to the end of the receive window), the papers' sequential
  sequence. M06 quotes the same 200 us per sub-aperture.
- RF bytes = n_sub x n_el x 400 samples x 2 B (whole record; the correlation itself needs 53).
- "Transfer at bulk rate" divides by `BULK_RATE_BYTES_S` = 37e6 B/s, which `common/config.py`
  describes as the after-loop bulk transfer rate on the liver bench, a planning figure. It is a
  lower bound for a per-pulse transfer of a few kB, whose fixed per-request cost is not measured.
- Papers' own figures: P04 "about 5 ms" for the whole process, limited by the link; M06 0.8 ms
  acquisition + ~3 ms ISA transfer + < 1 ms computation, < 5 ms total, and it cut the receive to
  one element per sub-aperture to keep the transfer down; M11 20 ms for the whole motion
  estimate. In all three the transfer of RF to the host dominates.

## 9. Not verified

- Why the lateral estimate is reversed and attenuated (section 5). This is the main open point.
- Whether the logged array-frame y agrees in sign with the element coordinates.
- The phantom's sound speed; the 6 us system delay is inferred, not measured directly.
- The 0.25 x median rule for working channels was set on these runs.
- The lag (section 7) to better than about +-20 ms for exp2; nothing for exp3.
- The second exp3 run (145013) got the lag measurement only.
- The estimator was not run on a per-sub-aperture transmit sequence (none exists in these runs),
  so nothing here says how the papers' method performs on data acquired the papers' way.
- The transfer times are a division by a bulk rate, not a measurement.
- The compactness rule and the farthest-point selection are one reasonable reading of P04's
  placement criterion; other layouts were not compared beyond the first (rim) version.

## 10. Follow-up diagnosis of the lateral error (`speckle_diagnose.py`, `speckle_diagnose_output.txt`)

This supersedes the candidate list of section 5 and corrects one statement of section 0.

- **The logged lateral axes are reversed relative to the element coordinates.** With the gate on
  speckle 10 or 20 mm in front of the focus the y estimate is -0.70 to -0.88 x logged y with no
  dependence on logged z (est y = -0.81 y - 0.01 z for the common point 10 mm in front), in both
  runs and for both ways of forming the beam. The x excursion is also reversed (estimate / logged
  -0.3 to -0.7). Both signs together are a 180 degree rotation about the array axis between
  `channels/xyz_m` and the logged array frame, not a mirror. The y sign is firm. The x sign is
  NOT settled: logged x is always 0.267 x logged y in these runs, so x cannot be separated from
  cross-talk of y, and the located bright reflector shows the opposite x sign (+0.3 to +0.4).
- **The bright reflector hardly moves laterally.** Located from arrival times on all 223
  channels with no sensitivity model: z moves about 1:1 with the log (0.8-1.15), the transmit
  term is 0.75 x logged z (model 0.81), the lateral position is only -0.16 to -0.27 x the logged
  lateral position, and it can be followed only to about 2 mm from home (y 1.9 mm) before most
  channels lose the echo. It is not a point target that translates with the phantom; that is why
  the gate at the focus shows a lateral gain of only 0.4.
- **Not an axial leak into y.** At the focus gate est y = -0.34 y + 0.22 z; logged y alone explains
  it better (R2 0.42) than logged z alone (0.31).
- **Correction to section 0:** z was not really "followed to 5 %" at the focus gate. The fitted
  per-sub-aperture z sensitivity there is about half the model, and a common lateral term of
  about -130 ns/mm adds to it; for this particular loop the two add up to the right excursion
  (est z = 0.48 z - 0.14 y in steps).
- **Paper-described configuration (track point in front of the focus), after reversing the
  logged x and y:** it follows the direction of all three axes but not the size. Home-to-far-end
  excursion, estimate / logged, 10 mm in front, common point: x 0.64, y 0.72, z 1.18; per-breath
  excursion error 1.4, 4.0, 0.9 mm RMS (x, y, z); over the whole run the accumulated error is
  several mm. 20 mm in front: 0.31, 0.67, 0.76.
- Untested: an independent check of the frame (a pure +y move with waveforms), the 180 degree
  reading against a y-only mirror, and why the lateral gain on speckle is 0.65-0.85 rather than
  the ~0.9 the peak estimator alone would give.
