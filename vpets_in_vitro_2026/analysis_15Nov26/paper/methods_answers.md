# Facts for the Methods section (15 Nov 2026 runs)

Sources: run-file attributes and settings JSONs read earlier, the analysis scripts in the parent
folder, and the analysis cache. The raw drive was not mounted when this was written; items that
need it are marked.

## 1. Reference waveform

- **Exp 1 (live sweeps and holds).** The boards' reference is the MEDOID of the still recording
  (10 s at home, taken after a 5 s settle): the recorded pulse with the smallest summed distance to
  the others. Setting `LIVE_REF_RULE = "medoid"`; stored as `phases/reference/live_reference/wf`
  with attribute `index`.
- **Exp 2.** Confirmed: the home reference is the medoid of the MOTION-phase pulses of one run
  (found without the arm log), applied to the other run. Computed offline from full waveforms.
- **Exp 3.** The numbers in report.md use the per-sample MEDIAN of the run's own still recording
  (1000 pulses), computed offline (`raw_l2_trace.py`, `onset_vpets.py`). Not a medoid.

## 2. Thresholds

- **Exp 1.** mu_rest and sigma_rest are over the quiet reference-phase pulses of the same run,
  each scored offline against the boards' reference (the medoid pulse itself left out).
  Threshold (a): all of them. Threshold (b): only those with normalised distance below 0.06
  (`SLIP_L2`).
- **Exp 2.** "0.032 ± 0.028" is run A's own still recording (1000 pulses, all included) scored
  against run A's motion-phase medoid: 0.0322 ± 0.0275. The same for run B: 0.0338 ± 0.0273. Each
  floor is used with its own reference when that reference is applied to the other run.
- **Exp 3.** The run's own still recording (1000 pulses, all included) against the median of
  that same recording, so the floor is in-sample.

## 3. Exp 2 runs A and B

- **Different draws**: `var_seed` 1 (run A, 14:28) and 2 (run B, 14:34); 15 breaths each. The
  filmed arm-only run (14:18) is seed 1 with 30 breaths, also a different sequence from run A.
- **Each was preceded by a 10 s still recording** (1000 pulses at 100 per second) after a 5 s settle.
- **Planned**: amplitude scale 0.856–1.069 (A), 0.863–1.037 (B) of 4 / 15 / 5 mm peak to peak
  (x / y / z); period 4.06–4.39 s (A), 4.04–4.38 s (B); peak speed 31.1 (A), 29.3 (B) mm/s.
- **Logged**:

| | Run A | Run B |
|---|---|---|
| Peak to peak x (mm) | 3.47–4.43 | 3.59–4.19 |
| Peak to peak y (mm) | 12.52–15.65 | 12.63–15.18 |
| Peak to peak z (mm) | 4.20–5.23 | 4.23–5.08 |
| Largest 3-D excursion per breath (mm) | 13.66–17.02 | 13.73–16.53 |
| Start-to-start period (s) | 4.08–4.42 | 4.06–4.56 |
| Time beyond 0.3 mm from home per breath (s) | 1.86–2.02 | 1.85–2.19 |
| Time within 0.3 mm of home between breaths (s) | 2.19–2.39 | 2.18–2.42 |
| Peak logged speed, 72 ms running mean (mm/s) | 31.7 | 106 (see note) |

  Note: the 106 mm/s in run B is a spike, not the breathing motion; run B is the run in which the
  arm fell behind its plan (setpoint stream stalled). Not examined further. The planned rest is
  1.6–1.76 s; the logged time near home is longer because the path leaves and approaches home
  slowly.

## 4. Arm log noise at rest

Standard deviation of the logged state over the 10 s still recording:

| | Run A (exp 2) | Run B (exp 2) |
|---|---|---|
| Fiducial x, y, z (µm) | 18.0, 8.5, 12.5 | 18.7, 8.6, 12.0 |
| Rotation vector x, y, z (millidegrees) | 1.15, 1.57, 1.84 | 1.12, 1.55, 1.93 |

Exp 1 and exp 3 still recordings: see `methods_arm_noise.md` (six runs, computed once the drive
was mounted): 17–18 / 8–9 / 12 µm (x / y / z) and 1.0–1.1 / 1.5–1.7 / 1.8–1.9 millidegrees, the
same as the two exp 2 runs.

## 5. Timing-slip pulses (fraction of still pulses in the high population)

- **Exp 1**: 4.9–10.1 % over the 17 sweep runs (the 10 Hz runs have only about 100 still pulses,
  hence the spread); about 5–7 % in the 100 Hz runs.
- **Exp 2**: 6.0 % (run A), 6.2 % (run B), of 1000 still pulses.
- **Exp 3**: 6.1 % (14:47), 7.5 % (14:50), of 1000 still pulses.
- Not counted during motion (the two populations cannot be separated by level there).

## 6. B-mode scanner (Image18.wmv)

Only what the screen overlay of the video shows: "LOGIQ" and "EDISON" (GE), probe "C1-6",
preset "AbdDetail", MI 0.5, TIs 0.3, depth scale 0–15 cm, clock 11/15/26 01:20:40 PM (about one
hour off the arm's clock). File: WMV2, 1152 x 864, 30 frames per second container; the scanner
delivers about 13.5 new images per second (inferred from frame differences). The exact model, the
transmit frequency and the scanner's own frame-rate setting are NOT RECORDED in any file or note.

## 7. Exp 1 still holds

- Hold duration 15 s (`STAIR_HOLD_S`); the analysis uses the last 10 s of each hold.
- Each offset is reached FROM HOME and followed by a return to home with another hold
  (`EXP1_STAIR_MODE = "from_home"`), not cumulatively.
- Lateral x (11:47): offsets ±0.1, ±0.2, ±0.3, ±0.4 mm, 3 visits each (24 offset holds), 25 home holds.
- Rotation (12:00): ±0.1°, ±0.2°, ±0.3°, 3 visits each (18 offset holds), 19 home holds.
- Moves between holds at 1 mm/s (`STAIR_SPEED_M_S`) for translation; the order of visits is in
  each run's `trajectory_meta` (`order`), not re-read here.

## 8. Latency: what is measured, what is modelled

**Speckle tracking, per estimate (Figure 4).**

| Term | Value | Status |
|---|---|---|
| Acquisition | 200 µs per sub-aperture, sequential | MODELLED, from Marquet 2006 (about 200 µs per sub-aperture); equals this array's 200 µs record end |
| Transfer | RF bytes / 85.9 MB/s | bulk rate MEASURED 14 Nov 2026 (`checkout/14Nov26/transfer_140722.json` 85.0 MB/s, `transfer_144627.json` 86.7 MB/s: after-loop readout of the whole array, 1000 iterations); applying it to one estimate's bytes is a MODEL: it leaves out any per-request overhead of reading a pulse out as it is taken, and assumes a few channels read out at the whole-array aggregate rate |
| Computation | 0.09–0.21 ms | MEASURED, single-threaded numpy on the analysis computer, median of 300 pulses |

- **Can it run at 100 Hz on this model?** Yes for every layout: with the measured bulk rate the
  totals run from about 0.7 ms (3 x 1) and 1.2 ms (4 x 7) to about 4.7 ms (12 x 19), all under the
  10 ms period. (With the 37 MB/s planning figure the largest was 7.5 ms.)
- **What would have to be true on the hardware.** The model has no fixed cost per readout. The
  only per-pulse waveform readout that has been timed on this platform says the fixed cost
  dominates: `sukesChip/claude-docs/findings/timing/realtime-turnaround-decomposition-2026-10-20.md`
  (20 Oct 2026, ICH array, 46 boards, Linux host, NOT this bench) measured about 1.8–1.9 ms of
  fixed cost per realtime pulse, a 2.7–3.25 ms period at 100 samples per channel and 11.2–11.6 ms
  at 1500 samples, reading all channels. If each sub-aperture transmit needs its own readout at
  that fixed cost, 4 sub-apertures cost about 4 x (0.2 + 1.9) = 8.4 ms plus data and computation
  (marginal at 100 Hz) and 8 or 12 sub-apertures do not fit in 10 ms. For the modelled figures to
  hold, the per-request overhead would have to be well under 1 ms, or all sub-aperture records
  would have to be read out in one request per estimate. Neither has been measured on the liver
  array bench.

**VPETS (live mode).** End-to-end fire-to-result time was NOT measured.

- **The "3.5 ± 1.2 ms" in report.md** is not a fire-to-result time. It is the lag between the
  result ARRIVAL stamps (`live/host_t`, host clock, taken when the L2 result reaches the host) and
  the arm log's time base, estimated in the 5 mm/s axial sweep from the position offset between
  the L2 minima of outbound and inbound passes divided by twice the speed. It mixes result
  latency with the arm logger's own lag.
- **What the run files do give.** In the live test phases there are no board timestamps
  (`board_t` is empty), so no per-pulse fire time. Two bounds are available:
  - The first L2 result of each run arrives 2.4–5.1 ms (median 3.6 ms) after the start command
    RETURNED and 4.6–8.4 ms (median 5.9 ms) after it was SENT (15 live runs at 100 Hz). The first
    fire lies after the command was sent, so fire-to-result for that pulse is under 4.6–8.4 ms.
    This is an upper bound that includes the program's start latency, on one pulse per run.
  - The boards wait for the host after every pulse, and the arrival interval holds 10.0 ms
    (median; 99th percentile 11.5–14.4 ms; 0.1–0.9 % of intervals over 15 ms), so the mean
    fire-to-result-to-resume loop is under 10 ms.
- `RESULT_LATENCY_S = 2 ms` in the settings is taken from the same 20 Oct ICH note and is marked
  UNMEASURED for this bench in `common/config.py`.

**Shortest bench measurement that would settle both** (nothing here was run; hardware is the
bench session's and Joseph's):

1. State: liver array connected, boards booted with the build used on 15 Nov, supply OFF or
   output disabled (no transmit needed for timing), arm not needed, phantom not needed.
2. VPETS live, 100 Hz, 60 s: record per pulse, on ONE host clock, the time the resume/trigger
   for pulse n is sent and the time its L2 result is received, plus the board-side fire
   timestamp carried back with the result (the live result packet would need the board's fire
   timestamp added if it does not carry one; otherwise use a client build that stamps it, as in
   the 20 Oct note). Report the distribution of (result received − resume sent) and, with the
   board stamp, (result received − fire).
3. Per-pulse waveform readout of a sub-aperture: realtime mode with the record limited to the
   channels of one 7-element cluster and to the gate actually used (about 54 samples at 5 MHz, or
   the full 400), 100 Hz, 60 s: same two stamps per pulse. Repeat with 4 clusters read in one
   request and as 4 separate requests, and with 19-element clusters. Report period achieved and
   the distribution of (data complete − resume sent).
4. Record host, NIC and its receive-coalescing setting (the 20 Oct note found 0.4 ms of it there).
