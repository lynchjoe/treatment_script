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
| H1 | Does board op 8 return f[0..K-1] in slot order, computed from the right slot? (DESIGN.md 8, `references.py:39`) | `hw_refs.py --array --k 8` | `finite`, `duplicate` and `recompute` per board; what f[K..9] hold | Pass: nothing. Fail: mref's layout assumption is wrong; stop |
| H2 | Do the boards clear FIRE after a `clear_user_flag_after` sync? | `hw_oneshot.py --array --out-dir <abs>` | `confirmed` on every board | Required for any cavitating run (treat.py refuses without it) |
| H3 | Does the loop's plumbing run on every board, and how fast does the Linux host turn a frame around? | `hw_loop.py --array --variant partition`, then `--variant offset`, K = 8, fake refs (**needs N4**) | Stamp present every frame on every board; partition or offset carried; achieved frame rate against `CAV_FRAME_PRF_HZ` (100 Hz); largest result gap against `MAX_FRAME_GAP_S`; decision latency (`array_io.py:230` assumes ~2 ms, untested) | `CAV_FRAME_PRF_HZ`, `MAX_FRAME_GAP_S`; **partition or offset** (DESIGN.md S5, chosen on the bench) |

H1-H3 can run while H4 is set up: the GE does not touch the array.

## 2. The GE on Linux (no array)

| ID | Question | Run | Read off | What it changes |
|---|---|---|---|---|
| H4 | Does the live scanner stream real pixels to Linux, with or without TLS, at what rate? | `hw_ge.py --host <ip:port>`, then `--auth` if refused | Connect with `auth=False` or `--auth`; **pixel content** (PyAppAPI FINDINGS 1: on Linux, `PROCESSING_CARTESIAN` of acquired data is a constant; no error); movie kind (FINDINGS 8); fps and dropped frames; mm per pixel | `GE_HOST`, auth default; whether the cartesian stream is usable; `CLIP_S` |

Today `hw_ge.py` has no pixel-content check. A blank clip would most likely fail step 8, but
by accident: a constant frame equals its own mirror, so `mad_first < mad_first_mirrored`
fails, and the report reads as a decode or mirroring problem. N1 makes the check direct and
lets the rendered stream be recorded in the same session for comparison.

## 3. Arm and GE, no supply: the imaging chain against the arm

| ID | Question | Run | Read off | What it changes |
|---|---|---|---|---|
| H5 | Does the UR5 follow the breathing path with the phantom loaded? | `motion_runs.py s2` at one angle | Arm-log tracking lag and peak error (`arm_io.tracking_report`). The fake arm assumes ~115 ms; `DWELL_STOP_MARGIN_S` assumes ~0.12 s | Breath extents and period (D10); `DWELL_STOP_MARGIN_S` |
| H6 | **How accurate are comp's targets?** pigMotion's trajectory against the motion the arm actually made | S2 at every `S2_ANGLES_DEG` on a sacrificial fiducial; pigMotion clicks; **N2** | Fit of pigMotion's displacement d_W(phase) to the arm's logged displacement in A over the same breath: rotation, **scale** (should be 1: checks mm per pixel), RMS residual, time offset | `S2_ANGLES_DEG`, `CLIP_S`, `S2_BREATHS`. A residual near the cloud size (2 mm) means comp cannot beat gated, whatever the boards do |

H6 is the only place in the plan where comp's targets meet ground truth. The residual
includes everything: hand-set probe angles, pigMotion's fusion, GE scaling, and gel that does
not move rigidly with the arm. H6 also gives a rotation for T_AW **without clouds**, which H7
cross-checks.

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
| H11 | **What does the treatment do to the speckle?** | `treat.py --params cavitate`, arms `none` and `gated`, sacrificial site; **N3** | (a) distance to the rest reference on dwell frames against cumulative fires (references going stale as the lesion forms); (b) dwell frames right after a fire against those after none (residual bubbles, 1 / FRAME_PRF later); (c) interrogation amplitude after treatment pulses (supply droop) | `CAV_FRAME_PRF_HZ`, `CAV_PULSES_PER_LOC`. If (a) drifts past threshold, gated and comp starve: that is a **design** change (refresh references during the run), not a parameter |
| H12 | Can the lesion be read out? | S7 on H11's site: B-mode volume and sectioning | Lesion visible and segmentable | `PRESCRIBED_PAD_MM`; D6 |

H11 is the test most likely to change the design. Nothing upstream of it can predict how a
lesion forming in the interrogation's own field changes the waveform it is compared against.

## 5. Code these tests need (proposed, not built)

| | What | Size |
|---|---|---|
| N1 | `hw_ge.py`: report each frame's min, max and std; FAIL on a constant stream, naming FINDINGS 1; `--processing rendered` to record the rendered stream in the same session (FINDINGS 9 and 12: `GetCurrentFrame`, geometry checked by H6) | small |
| N2 | Targets against the arm (H6): fit pigMotion's d_W(phase) to the arm log's displacement in A (rotation, scale, time offset, residual); a function in `targets.py` plus a CLI | ~150 lines plus tests |
| N3 | Rehearsal analysis (H10, H11): `hw_loop.analyse`'s arm-log interpolation applied to treat.py run files on the breathing path: per-frame targeting error, fire fraction, dwell distance against cumulative fires, post-fire against no-fire dwell frames | medium, plus tests |
| N4 | `hw_loop.py` cannot run cold on the real array today, though its docstring says it can: `--fake-refs` is refused with `--array` (`hw_loop.py:199`), no I3 file exists before the supply is on, and cold noise never passes `make_match`'s substitution limit (`treat.py:244`), so the run stops before the frame loop. Fix: allow `--fake-refs K` on the array **without** the supply, loading K distinct captured noise pulses into the slots with no substitution check (as `hw_refs.py` does) and nominal thresholds. Selection is meaningless cold; stamps, partition and offset switches, flags and frame rate are not | small |
| C1 | `config.SUKESCHIP_REPO` is `~/research/sukesChip` (`common/config.py:17`). The element table should come from the **imported** `histotripsy` package instead, so the table always matches the code that runs. `ge_capture.py:112` and `:140-141` (AppAPI, pigMotion) are `/Users/joel` paths | small |

The rest of the plan runs on scripts that exist today.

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
- S0 runs `../vpets_in_vitro_2026/session_calibration.py`, so the Linux machine needs that
  directory beside this one, not just `VPETS_motion_comp/`.
