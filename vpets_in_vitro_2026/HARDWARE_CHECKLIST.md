# Hardware checklist: what to measure before the experiments

Nothing in this folder has run on hardware. Every number produced so far came from a fake
arm and a synthetic array, and predicts nothing about the real system. This document lists
what to measure on each subsystem, one subsystem at a time, before any experiment run. Work
down it in order; each section assumes the ones above it passed.

For each item: **how** is the command or manual step, **record** is the number to write
down, **sets** is the constant or calibration field the result decides. Checkout steps write
their results to `checkout/<day>/<step>.json`.

```bash
PY=~/.venvs/vpets_in_vitro/bin/python     # the only environment with both histotripsy and armctl
cd ~/research/treatment_script/vpets_in_vitro_2026
$PY hw_checkout.py --list                 # prints every step and its flags
```

The same steps are lines in `run_vpets.py`: uncomment `checkout("<step>")` and run the master,
which passes your device flags and saves results under `/Volumes/T7/VPETS_invitro/checkout/`.

Run one group (arm, array, or one combined step) per invocation. The safety model
(what must be typed, when high voltage is live, what the fence cannot catch) is in
[DESIGN.md](DESIGN.md) section 11; read it before the first powered or moving step.

## 0. Before anything is switched on

| Check | How | Record |
|---|---|---|
| Disk space | `df -h ~` | Raw runs are about 8 GB per segment; keep > 50 GB free |
| Array identity and versions | `python3 -m histotripsy.utils.net.discovery` | Array name (liver), board count (34), firmware, client commit |
| Supply state before any firing test | `python3 ~/research/sukesChip/.claude/hooks/envelope.py probe` | Unreachable / output off / output ON (stop if ON). The scripts also force the output off right after connecting to the supply |
| Pendant | By hand | Program loaded, speed slider 100 %, payload set to the phantom + rod mass |
| Mount | Ruler / calipers | Installed TCP to phantom point offset (x, y, z in mm, tool frame); phantom dimensions; which face points at the array |
| Operating envelope for the session | You state it | Supply V and A, PRF, charge time; arm extents per axis, max rotation, clearance to the array face |

The envelope has no defaults anywhere in the code. The calibration script asks for it and
every script makes you confirm it by typing `confirm`.

## 1. Robot arm alone (no array code runs)

Needs a calibration file (section 2), so do section 2 first for a new mount; the arm steps
below then use it. Flags: `--robot-host <ROBOT_IP> --hardware --calibration <file>`.

| Step | Measures | Record | Sets / pass |
|---|---|---|---|
| `arm_packets` | Pose-packet loss and receipt jitter at 125 Hz with the arm idle | Loss %, jitter ms | Pass: loss well under 1 % |
| `arm_axes` | Guided 3 mm moves along +z and +x; you type which way the phantom moved | Matches / mismatch | Mismatch: re-teach (section 2) |
| `arm_speed` | Tracking lag and maximum tracking error at 5, 10, 15, 20, 25 mm/s | Lag ms and error mm per speed | Envelope `max_tracking_error_m`, `max_speed_m_s`. Speeds above about 20 mm/s have never been run |
| `arm_rotation` | Small pivots about the phantom point: lag, tool swing, drift of the phantom point as logged | Lag ms, drift mm | `config.TRACKING_LAG_S`. Servo rotation has never been run on this arm |
| `arm_long` | A 30 s stream: packet loss, settle | Loss %, settled yes/no | Pass: completes; streams over 15 s have never been run |

**Blocking moves (exp1 staircases, `EXP1_STAIR_MOVE_MODE = "move_pose"`): NEVER RUN ON HARDWARE from
this folder.** No checkout step covers them yet. Before the first staircase, with the arm alone,
check by hand on the pendant log and the run file:

| Item | Why |
|---|---|
| A 1 mm `move_pose` returns, and the logged pose settles on the target | armctl's own settle (1e-3 rad/s) may be below actual_qd noise: every move would then wait its full 2 s and log a warning; the hold still starts at the return |
| Ctrl-C during a move stops the arm within ~40 ms | Stop of a blocking move from another thread is verified in armctl only, not through these scripts; armctl's stopl uses a hard-coded 3 m/s^2 |
| The approach home is a blocking move in this mode | 5 mm/s, from at most 5 mm / 2 deg |
| At-rest jitter: logged pose during holds versus a servo run | The reason for this mode; compare `arm_log/p_m` in the holds (`phases/test/moves`) |

Also measure by hand, since no script can:

| Item | How | Why |
|---|---|---|
| Rod and phantom flex | Watch (or film) the phantom during the 25 mm/s excursions and at the stops, in water | Ground truth is the robot's tool point, not the phantom. Flex or lag shows up as detection error |
| Ringing after a stop | Same | Sets how long the holds must be before a pulse counts as "home" |
| Repeatability between runs | Run `arm_speed` twice and compare the logged paths | The live/raw comparison pairs two separate runs; their agreement bounds how fine it can be |
| Phantom corners versus the tank and array | By eye at each extreme of the envelope | The fence checks the corners against the array only if you gave the phantom dimensions at calibration; it never checks the tank walls |

## 2. Mount and session calibration

```bash
$PY session_calibration.py --robot-host <ROBOT_IP> --offset-mm <x> <y> <z> \
    --mount '<description>' --out calibration.json
```

The script only reads poses while you jog on the pendant. After teaching the lateral jog it
asks you to jog back to home, then does the guided 3 mm check. It also asks for the phantom's
edge lengths, the offset of its centre from the phantom point, and which face points at the
array; none of these has a default. Typing `unknown` for the dimensions skips the corner
check, and every run then prints a warning to verify corner clearance by eye.

If you know the array axes as robot-base directions, state them instead of jogging:
`--axes-base=<+z dir>,<+x dir>` (e.g. `--axes-base=+y,-x`; keep the `=`), or `CAL_AXES_BASE` in
`run_vpets.py`. Only home is recorded and the arm stays there; the guided 3 mm check is the same
and still catches a wrong sign. The calibration summary says whether the axes were stated or taught.

| Item | Record | Notes |
|---|---|---|
| Home pose | Phantom point at the array focus | The focus is at the phantom centre for the 10 x 20 x 20 cm block |
| +z jog (away from the array along its axis) | Direction confirmed by the guided move | A reversed jog would send every axial excursion toward the elements |
| +x jog (the array's long axis) | Direction confirmed | Sign of +x: check against element positions if unsure |
| Clearance | Minimum distance the phantom may approach the array face | Enforced on every trajectory, for the phantom point and, when dimensions were given, for the nearest corner |
| Phantom dimensions and facing | Edge lengths, centre offset, face toward the array | Lets the fence see a corner swinging toward the array under a pivot |
| Phantom sound speed | Time of flight through a known thickness, or the array echo from a known depth | Optional field `phantom_sound_speed_m_s`; scales the speckle track |

A calibration file is refused if it is not from today, unless `--allow-old-calibration`.

## 3. Array cold (no supply, no robot)

Flags: `--array`. Receive data is ADC noise here; these steps test the programs and the
data path, not the acoustics.

| Step | Measures | Record | Sets / pass |
|---|---|---|---|
| `array_cold` | Board loop period, spread of board timestamps across boards, ADC noise | Period ms, spread ms, noise counts | Pass: period matches the PRF; spread under about 0.3 ms |
| `trigger` | TTL pulses sent versus edges counted on a scope | Sent, counted; which connector | Trigger wiring for the S-Sharp. The edge has never been scoped |
| `transfer` | Fetch time of a full raw segment | MB/s | `config.BULK_RATE_BYTES_S` (assumed 37 MB/s); decides whether `RAW_FAST_HZ = 50` is practical |
| `live_check` | Board-computed norms against host-computed norms on the same pulses | Relative difference per channel and board | Pass: about 1e-7. Confirms the channel-to-result mapping the live mode assumes |

Things to watch that the steps do not report:

| Item | Why |
|---|---|
| Does result handling keep up at 100 Hz on this Mac in live mode | Measured only on a Linux host so far |
| Several receiving commands per iteration (10 events at 50 Hz, 14 at 10 Hz) | Never run; check the board period and that every record arrives |
| Buffer behaviour near the fill cap | The liver client predates the fix for a hang when the buffer fills mid-loop; segments are capped at half (`BOARD_FILL_FRACTION`) |
| Disk write keeping up while pages arrive | Assumed 400 MB/s |
| Element 17 | Shows no transmit transient; confirm and keep or remove it from `tx_dead_elements` |

## 4. Array with supply (no robot)

Flags: `--array --power-supply --ps-voltage <V> --ps-current <A>`, and the typed `ENABLE`.
A reflector or the phantom at the focus, fixed by hand or parked by the arm beforehand.

| Step | Measures | Record | Sets / pass |
|---|---|---|---|
| `array_hv` | Focal echo level over late-window level, clipped samples, for the interrogation pulse | dB, clipped count | `config.INTERROG_CT_S`, `INTERROG_GAIN_DB`. Pass: clear echo, no clipping |
| `reverb` | Time until the field is quiet after a rim-cluster transmit | Quiet time in us | `speckle_events.DELTA_EV_S` (spacing between events) |

Measure by looking at the echoes: live with `live_view.py --array --power-supply ...` (image,
peak, clipped count, time of the largest echo, and the L2 score against a reference captured
with `r` or `c`), or afterwards with `view_data.py <run file>`. The live view is untested on
hardware; start it cold (`--array` only) first.

| Item | Record | Sets |
|---|---|---|
| Arrival time of the focal echo | us after transmit | `config.RX_START_S` / `RX_DURATION_S` (now 120 us + 80 us; the pig uses 150 us) and the speckle gate centre `speckle_t_sys_s` |
| Rim-cluster echo SNR (7 elements each) | dB | `speckle_events.CT_SPECKLE_S` and gain (placeholders: 0.4 us, 6 dB) |
| Full-aperture pulse level | Clipping yes/no | `speckle_events.CT_FULL_S` (placeholder 0.12 us) |
| Element bandwidth | Fractional bandwidth of a focal echo | Speckle precision estimates assumed 0.4 |
| Sign of the per-channel receive offset | Compare echo timing across channels | `RX_OFFSET_SIGN` (assumed +1, unverified) |

Charge time of 2 us or more needs `--allow-high-ct`; 3 us or more is always refused.

## 5. Timing (arm and array together)

Run each of these alone. Flags: robot, calibration, array and supply flags together.

| Step | Measures | Record | Sets |
|---|---|---|---|
| `latency` | Delay between starting a loop and the first pulse, from a short known motion | ms, with its spread | `config.START_LATENCY_S` (assumed 0). Every raw-mode latency and timing error depends on it |
| (live result delay) | Delay from firing to the result arriving on the Mac | ms | `config.RESULT_LATENCY_S` (assumed 2 ms, from a Linux host). No step measures this yet |
| (board clock drift) | Drift of board clocks against the Mac over a long phase | ppm | Reported by the analysis; about 50 ppm expected |

Until these are measured, do not quote a latency, or a latency difference between methods,
smaller than the two assumed delays.

## 6. Geometry check with sound (arm and array together)

| Step | Measures | Record | Pass |
|---|---|---|---|
| `pivot_offset` | How far the focal region moves in the echo during 1 degree pivots | mm shift, correlation | Small shift: the tool offset is right. Large: re-measure the offset. This step is untested |
| First pivot of Exp 3 | Watch the phantom point by eye | Stays put / swings | A wrong offset swings it by about 2 L sin(angle/2) |

The robot log cannot reveal a tool-offset error: with a wrong offset it still reports zero
motion at the focus.

## 7. First combined runs

Do these short, in this order, one invocation each:

1. One live run of an axial excursion at 10 Hz, then 100 Hz (`exp1_motion_regimes.py --regime axial --mode live --rate 10`).
2. One raw run of the same motion at 10 Hz, then at `RAW_FAST_HZ`.
3. The analysis on the 10 Hz pair: board scores against host scores, and the two logged paths.
4. Look at where the automatic reference landed (the analysis prints its logged pose). If it is not at home, set `LIVE_REF_RULE = "home_medoid"`.
5. One live staircase at 10 Hz (`--regime stair_axial --mode live --rate 10`): three phases (10 s still reference, steps, 10 s drift). With the default blocking moves the test phase's array program is sized from an upper bound, 752 s (12.5 min) for 100 moves, while the arm finishes after roughly 4-8 min and waits at home; check `phases/test/moves` attrs `arm_finished_before_array_end` is true. Live results are written every second, so an abort keeps them. Check the drift phase has waveforms (`view_data.py`): a raw (after_loop) program run after the live test program in the same session has not run on hardware. Raw staircases at 50 Hz are refused (more than one segment). `stair_rotation` needs `EXP1_STAIR_MOVE_MODE = "servo"`. For the servo comparison, run the same staircase with `"servo"` (about 4 min).

## 8. Things only real data can settle

- Whether the reference threshold rule or a threshold calibrated on the reference phase
  should be the headline. Any number labelled "oracle" in the analysis output has its
  threshold tuned on the same pulses it is scored on and is not publishable as stated.
- The receive window, charge times, gains and event spacing listed above.
- Rotation amplitudes and speeds for Exp 1 (placeholders) and the loop shape for Exp 2.
- Whether the interrogation pulse responds to a pivot through direct echoes from moving
  material or through a change in the focal echo. Only the full-aperture pulse, or
  receive-focusing at full channel count, can separate them; the interrogation pulse's
  own focal time gate cannot.
- Whether a sub-aperture tracker reports false focal motion under a pivot, which depends
  on the phantom's sound-speed contrast with water.
