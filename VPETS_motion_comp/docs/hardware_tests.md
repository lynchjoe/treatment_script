# Hardware tests before the VPETS motion-compensation runs

What the bench has to tell us before `treat.py --params cavitate` runs on a real site, and
what in the code each answer changes. Everything in this directory already passes against
emulated boards, a fake arm and PyAppAPI's synthetic movie (and in an Arch Linux x86_64
container, December 2026). This list covers only what those stand-ins cannot answer.

## Mental model

The unknowns come in three layers, and the order of the day follows them:

1. **Plumbing on the real parts.** The new board-client features (multi-reference distances,
   one-shot FIRE, the 60-byte stamp, partitions), the Linux host's loop timing, and the GE's
   live stream on Linux. All are **cold or arm-only**: no supply. Pass/fail, and a failure
   stops the day.
2. **Geometry.** Does a point picked in the GE image land where the array steers? The arm is
   a ruler we control, so the imaging chain (GE → pigMotion → T_AW → targets) can be checked
   against **ground truth** before any cloud is fired, then cross-checked by the clouds.
3. **Acoustics.** Do the boards' distances tell the K references apart on this phantom? Do
   they still do so after the arm leaves and returns, and as the lesion forms? Only the
   supply can answer these. They set most of the PLACEHOLDER constants, and they are the
   tests most likely to change the design, not just a parameter.

Supply steps follow treatment_script CLAUDE.md 2.1: Joseph's permission for every run.

## 0. Bench facts to settle first (no code)

| Fact | Why it matters |
|---|---|
| Which array is on the bench (ICH and liver share board IPs, CLAUDE.md 2.3) | Element count, geometry, and `liverArrayConfig.csv` assumed everywhere |
| Boards run a client built from the reviewed `ai-changes` branch | Without it, H2 reports `not_supported`, H3's stamps fail, and partitions are refused. Those failures are correct, but they cost the morning |
| Linux network layout: boards `192.168.1.10x`, UR5 `192.168.1.12`, GE `192.168.1.201` (PLACEHOLDER), all in one /24 | One NIC plus a switch works. Two NICs on the same /24 send traffic out of whichever NIC the route table picks first. Record `ip -br addr` and `ip route` in the day's notes |
| Where sukesChip is checked out on the Linux machine | `common/config.py:17` reads the element table from `~/research/sukesChip` (see C1) |

## 1. Cold: the array with the supply off (CLAUDE.md 2.2, no permission needed)

| ID | Question | Run | Read off | What it changes |
|---|---|---|---|---|
| H1 | Does board op 8 return f[0..K-1] in slot order, computed from the right slot? (DESIGN.md 8, `references.py:39`) | `hw_refs.py --array --k 8` | `finite` and `duplicate` per board; what f[K..9] hold. `recompute` reads "not judged": check pulses return distances only (the board client exits on `raw_wf,ch_vals,board_val`, 2026-12-05), so a wrong distinct slot 1..K-2, or a board summing other channels, is not caught | Pass: nothing. Fail: mref's layout assumption is wrong; stop |
| H2 | Do the boards clear FIRE after a `clear_user_flag_after` sync? | `hw_oneshot.py --array --out-dir <abs>` | `confirmed` on every board | Required for any cavitating run (treat.py refuses without it) |
| H3 | Does the loop's plumbing run on every board, and how fast does the Linux host turn a frame around? | `hw_loop.py --calibration cal.json --fake-refs 8 --array --variant partition`, then `--variant offset` (N4) | Board side: stamp present, `stamp_count` = frame + 1 and `stamp_loop_idx` = location on every board, every frame; board readback: the majority of boards fired the selected slot's location (`majority_slot_eq_selected`, `majority_loc_eq_loc`, `no_majority_frames`), with no board on a different location (`wrong_location_boards` empty; `no_location_boards` lists the silent ones), the `STEER READBACK:` line; host side (`host_` fields): fired and withheld frames, slot switches. Achieved frame rate against `CAV_FRAME_PRF_HZ` (100 Hz); largest result gap against `MAX_FRAME_GAP_S`; decision latency (`array_io.py:230` assumes ~2 ms, untested) | `CAV_FRAME_PRF_HZ`, `MAX_FRAME_GAP_S`; **partition or offset** (DESIGN.md S5, chosen on the bench) |

H1-H3 can run while H4 is set up: the GE does not touch the array.

**Board steering readback (H3).** Option (b) was chosen (December 2026): steering is read back from
the boards.
- With `--steer-readback` (on by default in the cold hw_loop; `treat.py STEER_READBACK = False`), the
  treatment pulse gets a 2-sample receive, and each board returns a bulk record per fire. The record
  carries the steering row it fired from (`steering_idx` = location + partition × N) and the location
  in metres, live offset included.
- The host aligns each board's records to frames by time and by the fired/withheld pattern, never by
  location or slot, fitting each board's clock offset and drift rate.
- Each fired frame is judged by majority: the slot and the location reported by more than half of
  the expected boards (less any with ambiguous alignment). Not unanimity, because boards with dead
  receivers return no steering location on any pulse (liver array: boards 7 and 17). A frame where
  most boards are silent or split has no majority and fails.
- It reports from board data:
  - `majority_slot_eq_selected`: the majority slot is the host's selected slot;
  - `majority_loc_eq_loc`: the majority location is the expected location;
  - `no_majority_frames`: fired frames with no majority slot or location;
  - per board, frames it differed from the majority (`board_dissent`), split into
    `no_location` (not a table row: silent) and `wrong_location` (a different table row or slot:
    a real fault), listed as `no_location_boards` and `wrong_location_boards`;
  - completeness, and records on withheld frames.
- It prints a `STEER READBACK:` verdict line, e.g. `judged on all 32 boards; majority correct on
  2203/2203 fired frames (0 with no majority of 32 boards); no location from boards [7]; wrong
  location from boards []`.
- Off, the treat program is byte-identical to the pre-readback build (tested against a recorded call list).

Limits:
- Pattern alignment needs withheld frames. A run where nearly every frame fires (gated/none dwells)
  makes every board ambiguous and the verdict NOT JUDGED. The cold hw_loop fires about half the
  frames, which is the run to judge it on.
- Host-side jitter in the frame times (about 3 ms in a probe) can misplace a few rows without a flag.
  The bench run shows whether that matters.
- Untested until the bench: the end-of-loop bulk page arriving (10 s wait, recorded as
  `page_timeout`), real board clock drift, and the receive passing the client's `max_t_nuc` check.
- `READBACK_MIN_MARGIN` (3 rows) and `READBACK_MAX_RESID_FRAC` (0.2 frame) are PLACEHOLDERs.

## 2. The GE on Linux (no array)

| ID | Question | Run | Read off | What it changes |
|---|---|---|---|---|
| H4 | Does the live scanner stream real pixels to Linux, with or without TLS, at what rate? | `hw_ge.py --host <ip:port>`, then `--auth` if refused | Connect with `auth=False` or `--auth`; **pixel content** (PyAppAPI FINDINGS 1: on Linux, `PROCESSING_CARTESIAN` of acquired data is a constant; no error); movie kind (FINDINGS 8); fps and dropped frames; mm per pixel | `GE_HOST`, auth default; whether the cartesian stream is usable; `CLIP_S` |

`hw_ge.py` step 7 ("content", N1) FAILs as BLANK when over half the frames are one value, and step 9
(reopen) then does not judge the mirror and seek tests, which a constant clip would fail for the wrong
reason. If cartesian is blank, rerun with `--processing rendered`. Its geometry is then checked by
H6, and a stream that comes back at the host's default size (FINDINGS 12) is a WARN in step 5.

If H4 settles on rendered, set `GE_PROCESSING = "rendered"` in `run_motion_comp.py`; every GE child gets it.
Every take records its pixel statistics in its sidecar, and `ge_capture` warns at the take. `targets.py` refuses
a blank take, and any take on the host's default-size stream, whose mm per pixel is not trusted.

## 3. Arm and GE, no supply: the imaging chain against the arm

| ID | Question | Run | Read off | What it changes |
|---|---|---|---|---|
| H5 | Does the UR5 follow the breathing path with the phantom loaded? | `motion_runs.py s2` at one angle | Arm-log tracking lag and peak error (`arm_io.tracking_report`). The fake arm assumes ~115 ms; `DWELL_STOP_MARGIN_S` assumes ~0.12 s | Breath extents and period (D10); `DWELL_STOP_MARGIN_S` |
| H6 | **How accurate are comp's targets?** pigMotion's trajectory against the motion the arm actually made | S2 at every `S2_ANGLES_DEG` on a sacrificial fiducial; pigMotion clicks; **N2** | **As-used error** (headline, needs an I2 file: H7's, or a geometric one before it): d_A_arm − R_AW · d_W with no shift and s = 1, exactly what `build_targets` gives comp. Diagnostics: a free fit's rotation, **scale** (should be 1: checks mm per pixel), start-frame shift δ, and shape residual | `S2_ANGLES_DEG`, `CLIP_S`, `S2_BREATHS`; the pigMotion start frame. An as-used error near the cloud size (2 mm) means comp cannot beat gated, whatever the boards do |

H6 is the only place in the plan where comp's targets meet ground truth.

The free fit absorbs a wrong start frame, a wrong scale and a wrong rotation, so its residual is
**shape error only**: pigMotion's fusion, the clicks, hand-set probe angles, and gel that does
not move rigidly with the arm. A start frame 120 ms early leaves a 0.06 mm residual but a 1.8 mm
as-used error.

The as-used error includes all of those, so run `arm-check` again with `--registration` once H7
has produced I2. Before H7, a geometric I2 from the stated bench
(`registration.py geometry --origin-depth-mm 77.5 --x-positive left --flip-y|--no-flip-y`) can stand
in for it; it assumes the holder sits on the array axis, untilted, at the stated depth, so it cannot
catch a holder that is tilted or off-axis, which the cloud registration does. Warnings (PLACEHOLDER tolerances):
- as-used RMS above 1 mm;
- |s − 1| above 2 %;
- start-frame shift above 0.5 mm at peak speed;
- I2 rotation more than 2° from the arm-fitted rotation.

**H6 alone cannot catch a mirrored image frame.** The breathing path is nearly planar
(0.74 mm off its best-fit line), so a mirrored W fits as well as the true one with a proper
rotation. Only the comparison with the cloud registration (H7) catches it, and the rotation
about the path's long axis is weakly determined.

## 4. Supply on (permission each run)

Before this block, Joseph chooses treat.py's `no_cavitate` set (`NOCAV_CHOSEN`) and, for
H7 and H11, the `cavitate` sets of fire_clouds.py and treat.py. treat.py, hw_loop.py and
fire_clouds.py refuse a set still marked PLACEHOLDER on the real array. The interrogation
pulse itself (`INTERROG_CT_S`, `INTERROG_GAIN_DB`) transmits in H8-H11 as well.

| ID | Question | Run | Read off | What it changes |
|---|---|---|---|---|
| H7 | Can the clouds be seen and located, and does the registration agree with H6? | `fire_clouds.py --params cavitate` in a sacrificial region; `ge_capture.py stills`; `registration.py` | Each mark visible on B-mode, and after how many pulses; RMS against `RMS_WARN_M` (0.5 mm); rotation of T_AW against H6's rotation | `fire_clouds` cavitate set; `CLOUD_POINTS_A_MM` offsets; `PROBE_AXIS_TOL_DEG` |
| H8 | Do the references separate on this phantom? | `motion_runs.py s3` + `references.py` on a sacrificial site; then `hw_loop.py --array --power-supply` on the staircase | Dwell fraction (D9 refuses under 20 %); rest threshold against the motion distances; fraction selected == k at each held pose (the confusion between neighbouring references) | K, `REF_K_THR`, `S3_BREATHS`, `INTERROG_CT_S`, `INTERROG_GAIN_DB` |
| H9 | Do the references survive the arm leaving and coming back, and the wait between S3 and S6? | After H8's S3: arm to another site's home and back, wait the planned S3 → S6 interval, then `treat.py --params no_cavitate` (the capture phase is enough) | Substitution distances against `make_match`'s limit. treat.py already stores them | `SUB_MAX_SEP_FRAC`, `CAPTURE_BREATHS`; whether S3 must run right before its S6 |
| H10 | Dress rehearsal below cavitation: where would each arm have fired? | `treat.py --params no_cavitate` for `none`, `gated` and `comp`, breathing path; **N3** | Per frame: the phantom point from the arm log against the selected reference's target (comp's targeting error, and gated's); fire fraction per arm; projected treatment time; frame gaps | `DUTY_GUESS`, `TIME_MARGIN`. **Go/no-go for comp:** its error must sit well inside the cloud |
| H11 | **What does the treatment do to the speckle?** | `treat.py --params cavitate`, arms `none` and `gated`, sacrificial site; **N3** | (a) distance to the rest reference on dwell frames against cumulative fires (references going stale as the lesion forms); (b) dwell frames right after a fire against those after none (residual bubbles, 1 / FRAME_PRF later); (c) interrogation amplitude after treatment pulses (supply droop): **not recorded** by treat.py (no interrogation waveforms kept in the treat phase), so N3 reports it unavailable | `CAV_FRAME_PRF_HZ`, `CAV_PULSES_PER_LOC`. If (a) drifts past threshold, gated and comp starve: that is a **design** change (refresh references during the run), not a parameter |
| H12 | Can the lesion be read out? | S7 on H11's site: B-mode volume and sectioning | Lesion visible and segmentable | `PRESCRIBED_PAD_MM`; D6 |

H11 is the test most likely to change the design. Nothing upstream of it can predict how a
lesion forming in the interrogation's own field changes the waveform it is compared against.

H12's B-mode volume is read out by `lesion_scan.py`, the same sweep run before and after the
treatments. `scan` is an arm-only run (as `motion_runs.py s2`): the probe stays fixed at one angle
while the arm moves the phantom from home to -`SCAN_HALF_RANGE_M` along `SCAN_AXIS`, holds `LEAD_S`,
sweeps at constant `SCAN_SPEED_M_S` to +`SCAN_HALF_RANGE_M`, holds `TAIL_S` and returns home, so every
GE frame is a parallel slice at a known position and the three lesions, in a line along array x,
are all in the image plane. The constants are PLACEHOLDERs overridable on the command line;
`--probe-angle` and `--label` (pre / post, in the file name and params) are required, and `--plan`
prints the timeline, the clip length to ask the Linux side for (55 s with the defaults, started
within 5 s of the phase's "go") and the envelope verdict. A sweep wider than the calibration's
envelope is refused with the axis and the excess named (the defaults' +/-30 mm in y need a
calibration whose envelope states it), never a looser check. The clip, captured on Linux, is linked
on the Mac (`ge_capture.py link`) when it holds the whole sweep with its lead and tail stills
("sweep_in_clip") or lies inside the run. `table` writes `<stem>.scan.csv` (per frame: clip and
arm-clock time, the phantom's displacement along the axis from the measured arm pose, the other two
components, speed, in-sweep flag) and `<stem>.scan.json` (mm per pixel, image size, slice spacing,
clock offsets, and the position uncertainty, anchor slack x speed: 1 to 2 mm at 2 mm/s). The phantom
moving by +d puts the image plane at -d in the phantom (`slice_in_phantom_mm`). That uncertainty is
larger than a subtraction tolerates, so `align` registers the post stack to the pre stack by image
correlation (`--roi` away from the treated zone), resamples both onto one 0.1 mm grid and writes
`<pre>__<post>.aligned.npz` (pre, post, post - pre) and a quick-look PNG; segmentation is the
operator's. Read off: the shift and its correlation gain, and whether the lesions stand out in the
difference stack.

```bash
python lesion_scan.py scan --site site1 --label pre --probe-angle 0 --calibration cal_scan.json --plan
python lesion_scan.py scan --site site1 --label pre --probe-angle 0 --calibration cal_scan.json --robot-host <ur-ip>
python ge_capture.py link <day>/ge_scan/<stem>.mp4 <scan run>.h5 --clock-offset START.json END.json
python lesion_scan.py table <day>/ge_scan/<stem>.mp4
python lesion_scan.py align <day>/ge_scan/<pre>.mp4 <day>/ge_scan/<post>.mp4 --roi X0 Y0 X1 Y1
```

## 5. Code these tests needed (built December 2026)

| | What | Size |
|---|---|---|
| N1 | `hw_ge.py`: report each frame's min, max and std; FAIL on a constant stream, naming FINDINGS 1; `--processing rendered` to record the rendered stream in the same session (FINDINGS 9 and 12: `GetCurrentFrame`, geometry checked by H6) | small |
| N2 | Targets against the arm (H6): fit pigMotion's d_W(phase) to the arm log's displacement in A (rotation, scale, time offset, residual); a function in `targets.py` plus a CLI | ~150 lines plus tests |
| N3 | Rehearsal analysis (H10, H11): `hw_loop.analyse`'s arm-log interpolation applied to treat.py run files on the breathing path: per-frame targeting error, fire fraction, dwell distance against cumulative fires, post-fire against no-fire dwell frames | medium, plus tests |
| N4 | `hw_loop.py` cannot run cold on the real array today, though its docstring says it can: `--fake-refs` is refused with `--array` (`hw_loop.py:199`), no I3 file exists before the supply is on, and cold noise never passes `make_match`'s substitution limit (`treat.py:244`), so the run stops before the frame loop. Fix: allow `--fake-refs K` on the array **without** the supply, loading K distinct captured noise pulses into the slots with no substitution check (as `hw_refs.py` does) and nominal thresholds. Selection is meaningless cold; stamps, partition and offset switches, flags and frame rate are not | small |
| C1 | `config.SUKESCHIP_REPO` is `~/research/sukesChip` (`common/config.py:17`). The element table should come from the **imported** `histotripsy` package instead, so the table always matches the code that runs. `ge_capture.py:112` and `:140-141` (AppAPI, pigMotion) are `/Users/joel` paths | small |

Usage:

```bash
python hw_ge.py --host <ip:port> [--auth] [--processing rendered]
```

```bash
python hw_loop.py --calibration cal.json --fake-refs 8 --array --variant partition
```

```bash
python targets.py arm-check --site site1 --csv path/site1.csv [--registration <I2>]
```

```bash
python rehearsal.py analyse RUN.h5 [RUN.h5 ...] [--figures]
```

In `run_motion_comp.py`, `hw_loop(..., fake_k=K)` is allowed on the real array only with `USE_POWER_SUPPLY` off.

### Clips captured on the Linux machine (clock offset, link after transfer)

The Linux capture machine's clock is not synced to the Mac's (64 s ahead when measured), so its clips are
captured unlinked and linked on the Mac. Session, all on the Mac except the capture:

1. `python ge_capture.py clock-offset --out <day dir>` (ssh to `liverarray@192.168.1.91`; writes a new `clock_offset_<time>.json`).
2. On Linux, `ge_capture.py clips ...`, typing `none` for each arm-run file; copy the `ge_<name>/` folder to the Mac.
3. `clock-offset` again at the end of the session.
4. Per clip: `python ge_capture.py link <day>/ge_<name>/<stem>.mp4 <arm run>.h5 --clock-offset START.json END.json`.
   It runs capture's arm-run checks on `host_time_s - offset` (offset interpolated between the two files)
   and writes `<stem>.link.json`; the sidecar is untouched, and `targets.py` reads the link file.
   A clip passes if it lies inside the run, or if it holds the run's whole breathing motion (the arm
   log's first departure to last return), as with a one-breath run inside a 45 s clip. The link file's
   `arm_link.placement` says which case held, and for the second one where the breath sits in the clip
   (`motion_s_from_clip_start`, also printed).

## 6. Linux environment (from the Arch container, December 2026)

- Arch: Python 3.14.10 (the Mac venv has 3.14.5). Every dependency installs from wheels,
  UrRtde from git included.
- PySide6's display plugin needs `xcb-util-cursor`, `xcb-util-wm` and `xcb-util-keysyms`.
  Without them, Qt aborts at startup (PyAppAPI's GL context and pigMotion's GUI).
  Also install `glfw` (AppAPI) and `ffmpeg`.
- The AppAPI Linux SDK is x86_64 only.
- The container emulates x86_64 with no GPU and no devices: it shows that the code imports
  and its tests pass, not that the hardware answers.
- Results there: VPETS 194 passed, 12 skipped. The other 2 (`test_synthetic_arm`) pass with
  `VPETS_TEST_CLOCK=1`: emulated x86 manages ~4 frames/s, so the dose outruns the arm path.
  On hardware, that same failure is what H3 and H10 measure (path length is sized from
  `DUTY_GUESS` and the frame rate). pigMotion 177 passed (skips: example videos not copied).
  PyAppAPI 38 passed: the Linux HostLoader loads, has TLS, and decodes a synthetic frame.
- After N1-N4 and C1: Mac 247 passed. Arch container (`VPETS_TEST_CLOCK=1`): 231 passed, 14 skipped
  (pigMotion's own venv is not in the container). The 2 `hw_ge` subprocess tests need a display for Qt
  and pass under `xvfb-run`; the Linux machine's desktop provides one.
- S0 runs `../vpets_in_vitro_2026/session_calibration.py`, so the Linux machine needs that
  directory beside this one, not just `VPETS_motion_comp/`.
