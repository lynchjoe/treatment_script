# VPETS_motion: hardware testing checklist

`VPETS_motion/` is a rewrite of `VPETS_motion_comp/` and has never run on the array, the arm or
the scanner. This list takes it from "imports cleanly" to "trusted for a treatment", cheapest and
safest checks first. Each stage assumes the ones before it passed.

Reference numbers come from the runs of 2026-12-06 (`VPETS_motion_comp/docs/session_06Dec26.md`).

**How to use it.** Work top to bottom. Tick a box only when the stated result was seen. Write the
actual number next to an item when it differs from the expected one. A failed item stops the
stage: fix, then repeat the stage from its start.

**Rules that hold throughout**

- Every HOT run (stage 7 and 8) needs Joseph's go-ahead for that run. A go-ahead does not carry to
  the next run or to a rerun after an edit.
- COLD never connects the supply, but it relies on the supply's front-panel output being off.
  Check the front panel before typing `COLD`.
- Nothing in these tests may overwrite or delete a file on the T7. Every writer creates files
  exclusively; a refusal to overwrite is a pass, not a problem.
- Array stall at connect (no return after 45 s): Ctrl-C and relaunch. Not a test failure.
- After any abort that leaves the arm away from home: step 7 of `run_motion.py`
  (`arm.return_home(s.arm)`).

---

## Stage 0. Before the bench (no hardware)

- [ ] T7 mounted at `/Volumes/T7`.
- [ ] Which array is on the bench: liver array (34 boards). Stated by Joseph, not assumed.
- [ ] `run_motion.py` settings for the day:
  - [ ] `MODE = "COLD"`.
  - [ ] `CALIBRATION`, `NEW_CALIBRATION`, `SCAN_CALIBRATION` carry today's date.
  - [ ] `OFFSET_MM`, `MOUNT`, `ENVELOPE` match the mount actually on the arm (the values in the
        file are the ones of 2026-12-06: 17.5 cm rod, phantom 50 mm from the array).
  - [ ] `IMAGER["remote_python"]` set to the interpreter on the Linux machine (still `SET ME`).
- [ ] On the Linux machine: the repo is pulled to the commit under test, and the scanner password
      and PIN are available to a non-interactive ssh session. (Joseph does this; not something to
      hand to Claude.)
- [ ] Import check, from `VPETS_motion/`:
      `~/.venvs/vpets_in_vitro/bin/python -c "import run_motion, funcs.imaging, funcs.targets, funcs.lesions"`
      prints nothing and exits 0.

## Stage 1. Analysis code against the data of 2026-12-06 (no hardware)

Each tool has a commented "2026-12-06 check" block at the top. Uncomment it, run, compare, then
restore the file. All output goes to `/Volumes/T7/VPETS_motion/06Dec26/migration_check/`.

- [ ] `tools/link_clips.py`: six pairs linked (four motion clips, `pre2` and `post` sweeps), none
      refused.
- [ ] `tools/make_targets.py`: midpoint targets against the arm give **1.594 mm RMS, 3.021 mm
      max** (6 Dec: 1.59 / 3.02). Segmentations differ by about 1.13 mm RMS.
- [ ] The new `site2_targets.json` agrees with `06Dec26/targets_midpoint/site2_targets.json`
      (peak per axis within 0.05 mm).
- [ ] `tools/lesion_volume.py`: alignment shift **-0.024 mm**; volumes at threshold 15:
      **1.53 / 1.39 / 1.23 / 1.34 cm³** (uncompensated, thresholded, gated, always nearest).
- [ ] The figure and the interactive page open, and show four lesions 30 mm apart.
- [ ] Rerunning any of the three tools refuses to write over its earlier output.

## Stage 2. Arm only (no array, no scanner)

`USE_ARRAY = False`. Joseph at the e-stop for every motion.

- [ ] **Stale calibration is refused.** Point `CALIBRATION` at a file from 2026-12-06; the session
      stops before connecting to anything.
- [ ] **Step 0, `arm.calibrate`.** The guided check moves go the stated way:
  - [ ] array +z: phantom moves **away** from the array (robot -y).
  - [ ] array +x: phantom moves toward robot -x.
  - [ ] The file is written; the summary shows the envelope that was typed in `run_motion.py`.
- [ ] **Session opens** on today's calibration: prints the mount line and `[arm] connected`.
- [ ] **A typed word other than the one asked for stops the run** with the arm still, no
      protective stop, and `[session] closed`.
- [ ] **Step 1, `arm.shift_phantom`** with `SHIFT_MM = (0, 0, 15)`: the printed measured move is
      15.0 mm in z within 0.1 mm, under 0.1 mm on x and y; the new calibration is written.
- [ ] **A path outside the envelope is refused before any motion.** Set
      `ENVELOPE["speed_mm_s"] = 20` and start an imaging or treatment step: refused at the plan,
      before the `go` prompt. Restore the value.
- [ ] **Step 7, `arm.return_home`** from the shifted pose: prints `[arm] at home`; from home it
      prints `[arm] already at home`.
- [ ] After every item above the pendant shows no protective stop.

## Stage 3. Scanner over ssh (arm + GE, no array)

Scanner in B-mode, unfrozen, no other program connected to it.

- [ ] **Clock offset** (the commented line at the top of the `try` block): a
      `clock_offset_*.json` appears in the day's folder; the offset is tens of seconds and stable
      to a few ms between two calls (6 Dec: Linux ahead by 65.0 to 65.2 s).
- [ ] **Step 2, one `arm.image_breath`** at one angle:
  - [ ] a clip starts on the Linux machine with no second Claude session involved;
  - [ ] the arm makes one breath and returns home;
  - [ ] the clip is fetched to the Mac; no dropped frames reported;
  - [ ] the `[clip]` line shows the arm motion **inside** the clip window with at least
        `CLIP_MARGIN_S` of still frames at each end.
- [ ] Read the real start-up delay from that `[clip]` line and set `CLIP_START_LATENCY_S` to it.
      Repeat the item once with the new value.
- [ ] **Step 6, one short `arm.lesion_sweep`** (scan calibration, `SCAN_HALF_RANGE_MM = 10` is
      enough): the clip starts during the still at the start and ends during the still at the end,
      so neither the approach nor the return is in it.
- [ ] `tools/link_clips.py` on today's folder links both runs to their clips from the run files'
      own `clip` attribute.
- [ ] The run files of both have `kind = "arm"`, `aborted = False`, and name their clock-offset
      files.

## Stage 4. Array, COLD, no arm motion

`USE_ARRAY = True`, `MODE = "COLD"`. Supply front-panel output off; Joseph confirms.

- [ ] **Session opens COLD:** asks for the word `COLD`, prints
      `[COLD] boards told 65 V; supply not connected`. No supply call is made.
- [ ] **`bench/oneshot_check.py`:** verdict confirmed, every expected board read CLEARED on
      20 of 20 iterations; `oneshot_<HHMMSS>.json` written.
- [ ] **`bench/partition_rehearsal.py`** (8 partitions, 0.125 mm steps, 3 cycles):
  - [ ] every frame fires; 1200 frames;
  - [ ] a majority of boards report the stamped row on every frame;
  - [ ] boards with no readback are only the known ones (7 and 17 on the liver array); **no
        board reports a wrong row**;
  - [ ] charge times printed per partition, largest under 2 µs (6 Dec: 1.18 to 1.47 µs).
- [ ] Frame rate near 100 Hz and the largest frame gap well under 0.5 s (6 Dec cold: 100.7 Hz,
      one gap of 175 ms).

## Stage 5. Full COLD rehearsal with the arm

A COLD capture holds noise, so the run loads stand-in references (`vpets.cold_references`) and the
decisions mean nothing. What is being tested is the sequence, the timing, the bookkeeping and the
aborts.

### 5a. Reference-only (step 4)

- [ ] `treat.run(s, PLAN, reference_only=True)`: the arm settles, breathes `CAPTURE_BREATHS`
      breaths, and returns home.
- [ ] `[capture] N pulses x 260 channels` with N close to capture time × 100.
- [ ] The line `[COLD] no references in a capture of noise ... using vpets.cold_references`
      appears (expected in COLD).
- [ ] A `_refs.png` is written next to the run file; the run file has `kind = "refs"`.
- [ ] Nothing was asked about `ENABLE`; the supply was not touched.

### 5b. Aborts (the protective-stop fix)

Do each one, then check the three results listed below it.

- [ ] Ctrl-C **during the capture breaths**.
- [ ] Ctrl-C **during the treatment frames** (use 5c's settings).
- [ ] Ctrl-C **twice in quick succession** during the treatment.
- [ ] Typing anything but `go` at the "Treat with these references and charge times?" prompt.

After each:

- [ ] the arm stops and the pendant shows **no protective stop**;
- [ ] the log shows supply off / firing stopped / `[arm] stream halted` / `[arm] disconnected`
      **before** `[run file] closed (aborted: ...)`;
- [ ] the run file opens, has `aborted = True` with a reason, and its frame table columns all
      have the same length (`frames` attr `n_rows`).

Then `arm.return_home` if the arm stopped away from home.

### 5c. Uncompensated, short

`ARM = "none"`, `DOSE = "stop_at_fires"`, `STOP_AT_FIRES = 600`.

- [ ] Sequence: capture → references → figure → `go` → `[load] slots 0..7 <- captured pulses
      [...]` → treatment.
- [ ] Exactly **600** fires, in location order (locations 0..279 twice, then 0..39), then it
      stops on its own with stop reason "dose complete".
- [ ] Frame rate 95 to 110 Hz; 0 faults; 0 suspect frames; every stamp present.
- [ ] `partition` is 0 on every frame.

### 5d. Compensated, short

`ARM = "comp"`, `DECISION_RULE = "ratio"`, same dose.

- [ ] **Charge-time gate:** with `ALLOW_HIGH_CT = False` the run is refused at the charge-time
      check ("needs ALLOW_HIGH_CT = True"), before the treatment (6 Dec: 2.81 µs at the peak
      partition). Set it to `True` and rerun.
- [ ] 8 partitions uploaded; `[ct]` prints one line per partition; nothing at or above 3 µs.
- [ ] On fired frames, `partition == slot == selected`.
- [ ] On withheld frames (`fire = 0`) the location's count does not advance.
- [ ] Repeat with `DECISION_RULE = "nearest"`: every frame fires; `selected` is never -1.

### 5e. Gated, short

`ARM = "gated"`.

- [ ] Fires only on frames where slot 0 is selected; `partition` is 0 throughout.

### 5f. Refusals that protect a treatment

- [ ] A HOT treatment without today's confirmed `oneshot_*.json` is refused ("no confirmed
      one-shot record today"). This check sits after the supply prompt, so do it as the first
      item of stage 8, on a day folder that has no record yet, or skip it.
- [ ] `DOSE = "match_run"` pointing at a run with a different cube (change `CUBE_SEED`) is
      refused.
- [ ] `DOSE = "match_run"` pointing at 5c's run file gives the same per-location counts as 5c.
- [ ] A treatment started with the arm away from home is refused ("arm is not at home").

## Stage 6. Run-file check (after stage 5)

Open one complete run from 5c or 5d and one aborted run from 5b.

- [ ] Root attributes: `schema`, `kind`, `created_utc`, `closed_utc`, `closed_perf_counter`,
      `aborted`, `abort_reason`, `params`, `summary`, `git`.
- [ ] `git` names the commits of treatment_script, sukesChip and armctl, and says whether each
      tree was dirty.
- [ ] `params` records what was actually used: mode, site, arm, rule, pressure, dose, K,
      thresholds, cube, frame budget, breath path.
- [ ] `/phases/capture/wfs/interrogation` has shape (n_pls, 260, 400); `references/index` lists
      the captured pulses that were loaded.
- [ ] `/phases/treat/frames`: `count` at the last frame sums to the reported fires; `host_t` is
      increasing.
- [ ] `/arm_log` covers the whole run at about 125 Hz; its `packet_report` shows no lost packets.
- [ ] Treatment time computed from the file (last fired frame minus first frame) equals the
      summary's.

## Stage 7. HOT, interrogation only (needs Joseph's go-ahead)

Tank filled, array submerged, phantom at a location that will not be used for a lesion.
`MODE = "HOT"`, step 4 (`reference_only=True`). Only 0.4 µs interrogation pulses transmit.

- [ ] Session asks for `SUPPLY`, connects, forces the output off, sets 65 V / 5 A.
- [ ] Asks for `ENABLE` before the capture; prints `[supply] output ON`, and
      `[supply] output OFF` when the capture ends.
- [ ] References are chosen from real echoes (no `[COLD]` stand-in line).
- [ ] The figure shows: rest sitting well below its threshold; each in-motion reference dipping
      at its own phase in every breath; in-motion thresholds near 0.7 of each reference's energy.
- [ ] Rest threshold of the same order as 6 Dec (3 to 4 × 10⁷ counts²).
- [ ] The run ends with the output off; check the front panel.

## Stage 8. HOT, short treatment (needs Joseph's go-ahead, each run)

Same location. Today's confirmed `oneshot_*.json` must exist (stage 4).

- [ ] `ARM = "none"`, `STOP_AT_FIRES = 600`: `ENABLE` is asked twice (capture, then treatment,
      after the charge times are printed). Cavitation visible or audible; exactly 600 fires;
      0 faults; output off at the end.
- [ ] `ARM = "comp"`, `DECISION_RULE = "ratio"`, `ALLOW_HIGH_CT = True`, same dose: the load step
      goes straight from the capture to the treatment with **no matching refusal** (the old
      two-run design refused here three times on 6 Dec).
- [ ] Rest frames fire at a high fraction from the first second. (6 Dec: only 61 to 74 % of rest
      frames fired, because the references were 45 minutes old. With references seconds old this
      should be higher; record the number either way.)
- [ ] One Ctrl-C mid-treatment: output off first, then the arm stops with no protective stop,
      then the file closes as aborted.
- [ ] Frame rate 95 to 110 Hz hot (6 Dec: 99 to 108 Hz).

## Sign-off

- [ ] Stages 0 to 6 passed: the code is fit for a COLD rehearsal of a real plan.
- [ ] Stages 7 and 8 passed: the code is fit for a treatment.
- [ ] Commit under test: `________`. Date: `________`. Deviations noted above: `________`.
- [ ] `run_motion.py` restored to the day's real settings (`MODE`, `ENVELOPE`, `DOSE`,
      `STOP_AT_FIRES`, `ALLOW_HIGH_CT`, any tool's 6 Dec block commented out again).
