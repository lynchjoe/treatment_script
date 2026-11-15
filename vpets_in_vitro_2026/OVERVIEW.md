# VPETS in vitro 2026: overview

Scripts for four in vitro experiments supporting the VPETS paper revision. A UR5 moves a
gel phantom in front of the stationary liver array; VPETS classifies each interrogation
pulse as "in the reference configuration" or not; the logged robot pose is ground truth.

**Status: nothing here has run on hardware.** The code has only been exercised against a
fake arm and a synthetic array. Start with [HARDWARE_CHECKLIST.md](HARDWARE_CHECKLIST.md),
which lists what to measure on each subsystem first. [DESIGN.md](DESIGN.md) is the
interface reference; its section 11 is the safety model.

## Setup

- The array is fixed in the tank, facing sideways. The arm holds the phantom (about
  10 x 20 x 20 cm) on a rod; the array focus sits at a chosen point inside the phantom.
- That point's offset from the installed robot TCP is applied in Python only and lives in
  the session calibration file, along with the array axes in the robot frame, the home
  pose, your movement envelope and the clearance to the array face.
- Motion is servo streaming at 125 Hz, except Exp 1 staircases, which by default are blocking
  linear moves (`EXP1_STAIR_MOVE_MODE = "move_pose"`, never run on hardware; `"servo"` keeps the
  stream for comparison). Ground truth is the logged pose of the phantom point in array axes,
  never the command.

```bash
PY=~/.venvs/vpets_in_vitro/bin/python     # Python 3.14; the only env with histotripsy + armctl
cd ~/research/treatment_script/vpets_in_vitro_2026
```

## Files

| File | Purpose |
|---|---|
| `run_vpets.py` | **The one script to edit and run.** Your settings at the top; below them every action as a commented line. Uncomment what to run; each runs as its own process and asks go / skip / quit |
| `live_view.py` | Live receive image (BasicPlotter) of any experiment pulse, with the running L2 score against a captured reference |
| `view_data.py` | Viewer for a run file, a folder of runs, or checkout results |
| `session_calibration.py` | Teach home and the array axes (or state the axes as robot-base directions with `--axes-base=+y,-x`, set by `CAL_AXES_BASE`), state the envelope, guided direction check; writes the calibration file |
| `hw_checkout.py` | Separately runnable hardware checks per subsystem (`--list`) |
| `exp1_motion_regimes.py`, `exp1_analysis.py` | Experiment 1 |
| `exp2_closed_loop.py`, `exp2_analysis.py` | Experiment 2 |
| `exp3_pivot_about_focus.py`, `exp3_analysis.py` | Experiment 3 |
| `exp4_speckle_stress.py`, `exp4_speckle_analysis.py` | Experiment 4 |
| `common/` | Shared layer: geometry and trajectories, calibration, arm logging, array programs, run files, clock alignment, VPETS maths, speckle events and estimator, synthetic source |
| `tests/` | Hardware-free tests (`$PY -m pytest`, about 5 minutes) |

Through `run_vpets.py`, everything is saved under `SAVE_ROOT` (`/Volumes/T7/VPETS_invitro`):
`expN/<day>/` for runs, `calibration/`, `checkout/<day>/`; the drive has a `README.md` with the
layout. The settings in force are saved next to each run and inside the run file. A script run
directly, without the master, keeps its in-file defaults and writes to `save_data/<day>/`.

## Two run modes

Each motion is run twice along the identical commanded path.

| Mode | What is recorded | Rates | Notes |
|---|---|---|---|
| `live` | Interrogation pulse only. The boards compute the L2 norm against a reference held on the boards and return numbers; no test waveforms | 100 Hz, 10 Hz | The method as used in vivo. Reference phase waveforms are saved. Runs can be long |
| `raw` | Every waveform: interrogation pulse plus the speckle events, written straight to disk | `RAW_FAST_HZ` (50 Hz), 10 Hz | For offline analyses and speckle tracking. One phase must fit one board buffer: about 78 s at 50 Hz, 282 s at 10 Hz, then a transfer of about 4 minutes |

Every run is a reference phase (a few cycles of the motion) followed by a test phase; Exp 1
staircases differ (below). Run
names carry a fingerprint of the commanded path, and the analyses only treat a live run and
a raw run as a pair when the phases and fingerprints are identical.

On hardware, one run per invocation: one regime or condition, one mode, one rate.

## Experiment 1: motion regimes

Does VPETS call the phantom "home" only when it is home, and how far must it move first?

- **Motions:** out-and-back excursions along the acoustic axis, each lateral axis, and
  rotation about the acoustic axis (22.5 mm at 25 mm/s; rotation values are placeholders),
  with holds at home; and staircases of small steps (0.25, 0.5, 1, 2, 3 mm; rotation steps
  are placeholders), each step out and back, 10 visits per step in shuffled order (stored seed).
- **Staircases measure resolution.** Reference = 10 s with the arm holding at home (the
  stationary set; its medoid goes to the boards). Test = the steps, live scores only. Live runs
  then add a 10 s "drift" set at home with full waveforms (`REF_STILL_S`, `DRIFT_STILL_S`). A
  10-visit raw staircase does not fit one 50 Hz segment and is refused (raw staircases deferred).
- **Staircase moves (`EXP1_STAIR_MOVE_MODE`).** `"move_pose"`: each step is one blocking
  move, then the hold, nothing sent while holding; reference and drift send no motion command.
  The array program is sized from an upper bound of the sequence (752 s for 100 moves, against
  ~4-8 min of real motion) and always runs to the end; the arm then sits at home. Commanded
  targets and move/hold times are in `phases/test/moves`. `stair_rotation` is refused in this
  mode (use `"servo"`). Run names carry `-movepose-`. Never run on hardware.
- **Continuous sweep (`EXP1_STAIR_MODE = "sweep"`).** Instead of steps and holds (after a move the
  arm hops 0.1-0.25 mm for up to ~2.5 s, so 2 s holds are not stable levels), the test phase goes
  home -> -3 mm, then 10 cycles of -3 -> +3 -> -3 mm at 5 mm/s with no holds, then home (27 s);
  the arm crosses home at cruise speed 20 times. `"servo"` only (`"move_pose"` is refused).
  `stair_rotation` pivots about the acoustic axis through the phantom point instead, -2 -> +2 deg
  at 2 deg/s (45.5 s; angles stored in rad keys). Settings `EXP1_SWEEP_EXTENT_M`,
  `EXP1_SWEEP_SPEED_M_S`, `EXP1_SWEEP_CYCLES`, `EXP1_SWEEP_EXTENT_RAD`, `EXP1_SWEEP_ROT_SPEED_RAD_S`. Run names carry `-sweep-`; the extent, speed,
  cycles, axis and labelled segments (lead-in, each pass and its direction, return home) are in the
  run file. On the axial regime the sweep goes 3 mm toward the array: the clearance check applies.
- **Settle before still sets (`EXP1_STILL_SETTLE_S`, 5 s).** Before the still reference and the
  drift set record, the arm is left still at home with nothing commanded for this long (every
  staircase mode). Adds wall time, not pulses.
- **Threshold chosen in analysis, not at acquisition.** For a stationary reference:
  mean + k std of the set's distances to its medoid, k swept. Reported noise floors: ideal
  (reference set), practical (returned-home holds of the test), the drift set to its own medoid,
  and the drift set to the first reference. Detection vs step uses the logged displacement.
- **Run:** `$PY exp1_motion_regimes.py --calibration <file> --regime axial --mode live --rate 100`
  (`--plan` prints durations and segments without touching a device).
- **Outputs:** score against logged displacement with the decision shaded; accuracy,
  sensitivity, specificity; fraction of pulses called home while displaced by more than X;
  threshold sweep over k; minimum detectable displacement from logged position, with the
  sampling floor (speed / rate) beside it; detection probability against step size;
  detection latency; a regime-by-rate bar chart and a table of every number.

## Experiment 2: closed loop

Multi-configuration classification on a respiration-like loop, validated against the robot.

- **Motion:** a tilted ellipse (15 mm by 5 mm peak to peak, lateral x axial plane) with a
  long dwell at one end, 4 s period, 3 reference cycles and 18 test cycles.
- **Run:** `$PY exp2_closed_loop.py --calibration <file> --mode raw --prf 50`
- **Outputs (raw runs):** references placed around the loop by logged position; per
  configuration sensitivity, specificity and confusion matrix including "untracked";
  capture range along the path; timing error; fraction of time per configuration;
  untracked-interval durations; multi-match counts under both tie rules; results against
  number of configurations; the Fig. 9 equivalent with true configuration on the same axis.
- **Outputs (live runs):** the dwell-only result at the operating rate: sensitivity,
  specificity, capture window, duty cycle, entry and exit timing.
- Two threshold schemes are always reported and labelled: thresholds calibrated on the
  reference phase at a target specificity (headline), and the paper's rule.

## Experiment 3: pivot about the focus

Does VPETS respond when material away from the focus moves while the focal point does not?

- **Conditions:** `pivot_<axis>` (ramps to 3 degrees at 1 degree/s about each axis
  perpendicular to the acoustic axis; the acoustic axis as a control), `stair_<axis>`
  (0.05 to 2 degrees), `match_<axis>_<mm>` (pure translation by the distance material at
  that lever arm travels, same time course), `misset_<axis>` (the same ramps about a point
  3 mm off the focus).
- **Run:** `$PY exp3_pivot_about_focus.py --calibration <file> --mode live --prf 100 --conditions pivot_x`
  (a match condition with real devices also needs one `--match-mm`; in `run_vpets.py` that is
  `exp3("match_x", "live", 100, match_mm=20)`, one line per lever arm)
- **Outputs:** angle at first detection with the residual focal translation and the
  displacement of material at several depths at that moment; detection probability against
  angle; rotation-versus-translation lever arm; and, for raw runs, the split of the
  distance into focal, pre-focal and post-focal parts, plus the same on the full-aperture
  pulse.

## Experiment 4: speckle-tracking comparison

A sub-aperture speckle tracker (Pernot 2004 / Marquet 2011 / Bour 2018, plus modernised
variants) as the baseline, from the raw runs of any experiment.

- **Recorded in every raw run:** eight rim clusters of seven elements, each received on
  all elements, plus one full-aperture focused pulse; at 10 Hz, four repeat pulses 10 ms
  later for de-aliasing. Sub-apertures are formed offline, so their number is an analysis
  parameter.
- **Run:** `$PY exp4_speckle_analysis.py <live run> <raw run> ...`; `exp4_speckle_stress.py`
  adds a 10 Hz speed sweep.
- **Outputs:** the 3D track against logged displacement per mode and sub-aperture count;
  detection-only scores with no localisation; ROC, sensitivity and minimum detectable
  displacement for each method on a common displacement axis; three classifier variants
  (live board norms, offline from raw waveforms, their agreement); behaviour on pivot runs;
  and a cost table per estimate (transmit events, gather time, data that must leave the
  boards, host computation), with the minimum a board-side correlator would need stated
  alongside so the readout cost is not overstated.

## Safety, in brief

- Nothing moves or fires on defaults: a real arm needs `--robot-host` and a calibration
  made today for that robot with its axes confirmed; the supply needs `--array
  --power-supply --ps-voltage --ps-current`.
- You type `confirm` for the calibration summary, `go` before each motion, `ENABLE` once
  per run for high voltage. Anything else aborts.
- High voltage is on only from just before a phase's acquisition until its data is back.
- Every trajectory, and every blocking move (again from the measured pose right before it is
  sent), is validated against your envelope and the clearance before anything connects; a
  runtime fence checks each setpoint and the measured pose (in blocking-move phases a monitor
  thread checks the measured pose and its age every 4 ms and stops the arm).
- Ctrl-C stops the stream (or the blocking move in flight, by `arm.stop()`), ends the array
  execution, switches the supply off and ends the whole invocation. Live scores already
  received are in the file (written every second), marked incomplete.
- The supply output is forced off right after connecting, in case it was left on.
- The fence checks the phantom's corners against the array only if you gave its dimensions
  at calibration. It cannot see a calibration that is wrong but self-consistent (a wrong
  tool offset, a wrong clearance), the tank walls, cables or obstacles. Watch the first run
  of every new motion.

## Known limits of the results

- **Oracle numbers.** Any result labelled `oracle` has its threshold tuned on the same
  pulses it is scored on. It is an upper bound, not a publishable operating point. The
  counterpart calibrated on the reference phase is reported beside it.
- **Latencies** depend on two unmeasured delays (loop start to first pulse; pulse to live
  result). Each is carried as a separate systematic uncertainty until the checkout's
  latency step has run; differences smaller than that are reported as not resolved.
- **The paper's threshold rule** does not carry over to mid-cycle configurations, and the
  automatic reference can land slightly off home when holds are short. The analyses print
  where the reference landed; `LIVE_REF_RULE = "home_medoid"` restricts it to home pulses.
- **Experiment 3.** The robot log cannot reveal a tool-offset error, so "the focus did not
  move" rests on the mis-set control and the speckle track. The interrogation pulse's own
  focal time gate is not focus-selective (it is a shell of range with eight foci); only
  the full-aperture pulse, or receive focusing at full channel count, isolates the focus.
- **Paired runs** are separate runs: robot repeatability between them bounds how fine the
  live-versus-raw comparison can be, and it is unmeasured.
- **Raw readout** is a cost of speckle tracking as implemented here, not of the method in
  principle; a board-side implementation would remove most of it.

## Constants you will set

Set these in the SETTINGS block of `run_vpets.py` (`--print-settings` lists each one and the
module that uses it). The table gives where each lives when a script is run directly.

| What | Where | Now |
|---|---|---|
| Receive window | `common/config.py` `RX_START_S`, `RX_DURATION_S` | 120 us + 80 us = 400 samples, every event (the pig script uses 150 us) |
| Interrogation charge time and gain | `INTERROG_CT_S`, `INTERROG_GAIN_DB` | 0.4 us, 6 dB |
| Raw high rate | `RAW_FAST_HZ` | 50 Hz; lower if the hardware cannot keep up |
| Reference rule in live mode | `LIVE_REF_RULE` | `medoid` |
| Speckle pulse charge times, gains, spacing | `common/speckle_events.py` | Placeholders |
| Excursion, rotation, staircase, loop, pivot numbers | `common/config.py` and the top of each experiment script | Rotation values are placeholders |
| Assumed delays | `START_LATENCY_S`, `RESULT_LATENCY_S` | 0 and 2 ms, unmeasured |
| Transfer rate, board fill fraction | `BULK_RATE_BYTES_S`, `BOARD_FILL_FRACTION` | 37 MB/s assumed; 0.5 |

## Differences from the current pig scripts (deliberate)

Receive starts at 120 us, not 150 us. The supply is enabled only around acquisitions. The
live test loop is a plain loop with no gate. A trigger fires on every interrogation pulse.
The reference set is kept in the run file.
