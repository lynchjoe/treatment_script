# VPETS in vitro 2026: shared layer (`common/`)

**Revision 2 (modes) is summarised in section 10; read it first if you wrote against the
first version.**

**Fourth pass: sections 11 (safety model), 12 (checkout steps) and 13 (pig refactor) supersede
anything earlier that disagrees.**

Interface reference for the people writing the four experiment scripts (exp1 motion regimes,
exp2 breathing motion, exp3 cone pivot, exp4 speckle comparison; the former exp2 closed loop is
`legacy_closed_loop.py`, see section 20, and the former exp3 pivot is `legacy_pivot.py`, section 21) on top of this layer. Nothing here
has run on hardware; section 7 lists what that means call by call.

```
vpets_in_vitro_2026/
  common/            config, geometry, calibration, arm_io, array_io, synthetic, runfile, sync, vpets, session
  session_calibration.py   taught poses -> calibration.json (read-only robot connection; --dry-run)
  hw_checkout.py           graduated hardware checks (rotation, speeds, >15 s stream, packets, cold array)
  tests/                   pytest, hardware-free
  save_data/<ddMonyy>/     run files (created on first run; gitignored by the repo's *.h5 rule)
```

Interpreter: `~/.venvs/vpets_in_vitro/bin/python` (3.14, histotripsy + armctl editable). Tests:
`cd vpets_in_vitro_2026 && ~/.venvs/vpets_in_vitro/bin/python -m pytest` (~25 s, all fakes).
Experiment scripts live in this folder next to `common/` and import `from common import ...`.

## 1. Mental model

A run is a list of **phases** (normally `reference`, then `test`, same motion). During a
phase the UR5 streams a precomputed **trajectory** of phantom states at 125 Hz on a worker
thread, while the main thread runs the array: one **iteration** = an ordered list of
**events** (pulse kinds), repeated at the PRF; the iterations of a phase are split into
**segments**, each one `after_loop` loop execution whose waveforms are buffered on the
boards and fetched when the loop ends. Every RTDE packet is logged (host time, controller
time, actual and commanded pose). Everything goes into one HDF5 file per run; clocks are
aligned and scores computed offline from that file only.

Terms: phase (reference/test) > segment (bounded acquisition) > iteration > event (one
sync command, one receive on all 238 usable elements) > transmit group (one `fireAt`).

## 2. Conventions

- SI everywhere inside (m, s, rad, Hz). Waveforms int16 ADC counts; all waveform
  arithmetic in int64/float64 (`vpets` casts; never square int16 differences).
- **Array frame A** = the liverArrayConfig.csv element frame: elements at z < 0 on a
  0.142 m sphere about the origin, +z = acoustic axis pointing away from the array, A x = the
  CSV X direction. Its origin is the phantom point at the taught home pose (= focus).
- **Phantom state (p, R)**: phantom-point position in A and phantom rotation relative to
  home, in A. A point fixed in the phantom at home position q is at `R @ q + p`. Home = (0, I).
- Robot poses are installed-TCP poses in the base frame, UR rotation vectors. The
  TCP -> phantom-point offset is applied in Python only (`Frames`).
- Time bases: host `time.perf_counter()` (everything is aligned to it), each board's
  CLOCK_MONOTONIC (raw, per channel), the UR controller `timestamp`.
- Waveform rows = `ChannelMap.element` (global element numbers, 238 = 260 minus the 22
  `BadRxDev`). Positions `ChannelMap.xyz_m`. Records are offset by
  `2 x SyncLagCorr x 10 ns` relative to their own transmit (`ChannelMap.rx_offset_s()`);
  irrelevant to VPETS, required for any coherent sub-aperture processing (exp4).

## 3. Module reference

Signatures are abbreviated; every function has a full docstring with units and shapes.

### config
Module-scope constants with units: file locations (`SAVE_DIR`, `CALIBRATION_PATH`,
`LIVER_CONFIG_CSV`), acoustics (`SOUND_SPEED_M_S`, `F0_HZ`), the pig interrogation pulse
(`INTERROG_*`), receive window (`RX_START_S = 120e-6`, `RX_DURATION_S = 80e-6`,
`RX_FS_HZ = 5e6`), TTL (`TRIG_*`), PRFs, power supply (`USE_POWER_SUPPLY = False`,
`PS_VOLTAGE = PS_CURRENT = None`), board-memory sizing, robot limits, default motions
(`EXCURSION_M = 0.0225`, `EXCURSION_SPEED_M_S = 0.025`, ...), hard envelope caps, synthetic
model parameters, `START_LATENCY_S`. Override by passing values; never mutate.

### geometry
| name | what |
|---|---|
| `rotvec_to_R(rv)`, `R_to_rotvec(R)`, `rot_angle(R)`, `axis_angle_R(axis, angle)` | batched rotations (rad) |
| `pose_to_T(pose)`, `T_to_pose(T)`, `T_inv(T)` | UR pose (..., 6) <-> 4x4 |
| `rotate_about_point(p, R, Rd, c)` | apply rotation Rd about point c (A) to states |
| `Frames(R_BA, p_BA, T_TP, home_tcp)`, `.from_calibration(cal)` | frame conversions |
| `Frames.array_from_tcp(tcp) -> (p, R)`, `.tcp_from_array(p, R) -> tcp`, `.tcp_to_pp(tcp) -> T_BP` | TCP pose(s) <-> phantom state(s) |
| `Envelope(...)`, `.from_dict`, `.to_dict` | user envelope (calibration.json) |
| `smooth_ramp(dist, v_max, a_max, dt)` | rest-to-rest 1-D profile, raised-cosine acceleration |
| `Trajectory(p, R, mark, rate_hz, meta)`, `.t`, `.duration_s`, `.rotvec`, `.end()`, `.then(other)` | phantom states at 125 Hz |
| `hold(p, R, duration_s)`, `move_linear(p0, R0, p1, v_max, a_max)`, `rotate(p0, R0, axis, angle, center, w_max, alpha_max)` | building blocks |
| `excursion(axis, dist_m, speed_m_s, accel_m_s2, hold_s, repeats)` | home -> +dist -> home, holds between |
| `rotation_excursion(axis=(0,0,1), angle_rad, w_max, alpha_max, hold_s, repeats)` | rotation about an axis through the phantom point and back |
| `staircase(axis, levels_m, hold_s, speed_m_s, accel_m_s2)` | visit offsets in order with holds, return home |
| `tilted_ellipse(u1, u2, a_m, b_m, period_s, dwell_frac, n_cycles)` | closed loop, dwell at end-exhale (= home), phi = pi(1 - cos pi s) timing |
| `pivot(axes, angle_rad, w_max, alpha_max, hold_s)` | 0 -> +a -> -a -> 0 about each axis through the phantom point |
| `approach(p0, R0)` | slow servo move from a measured state to home |
| `validate_trajectory(tr, frames, env, limits, current_tcp=None)` | raise `EnvelopeError` before anything is sent |
| `RuntimeFence(frames, env).check_target(tcp)`, `.check_measured(tcp, commanded_tcp)` | runtime guard, raises `FenceViolation` |

```python
from common import geometry as G
tr = G.excursion((0, 0, 1), dist_m=0.0225, speed_m_s=0.025, hold_s=2.0, repeats=3)   # along the acoustic axis
tr2 = G.hold(*tr.end(), 1.0).then(G.staircase((1, 0, 0)))                            # pieces must be continuous
G.validate_trajectory(tr, frames, env, arm_io.default_limits())
```
`validate_trajectory` checks: finite; at rest at both ends; |p . e_k| per axis, |p|,
rotation angle; phantom-point speed, angular speed, acceleration, angular acceleration;
installed-TCP distance from home; TCP per-step translation/rotation <= ServoGuard limits /
1.5; first pose vs the measured pose within the ServoLimits first step. The fence checks
every target and the newest measured packet before every setpoint (measured poses get
`fence_margin_*` of slack and must stay within `max_tracking_error_m` of the setpoint in
effect). It is the only guard on motion: armctl has none and the sukesChip envelope hook
does not see armctl calls.

### calibration
| name | what |
|---|---|
| `load(path, *, allow_dry_run=False) -> dict` | read + validate; refuses missing/invalid files and dry-run files for real hardware |
| `validate(cal)` | schema, R_BA proper rotation, origin and axes recomputed from the taught poses, envelope within hard caps |
| `build(robot_host, tcp_to_pp_m, taught, envelope, ...) -> dict`, `save(cal, path, overwrite=False)` | used by session_calibration.py |
| `axes_from_taught(home, axial, lateral, T_TP) -> (R_BA, origin)` | z from the axial jog, x from the lateral jog made orthogonal |
| `frames(cal)`, `envelope(cal)`, `default_envelope()`, `fake_calibration()` | helpers |

Schema is in the module docstring (`R_BA` columns = A axes in base; `dry_run` flag).

### arm_io
| name | what |
|---|---|
| `open_arm(host, *, read_only=False, fake_kwargs=None)` | context manager: UR via `connect_arm("ur", host=...)`, or `FakeURArm` when host is None |
| `preflight(arm) -> dict` | slider 100 %, safety NORMAL, program PLAYING, else `PreflightError` |
| `default_limits()`, `servo_params()` | ServoLimits (0.05 m/s, 10 deg/s, first step 1 mm / 0.5 deg), URServoParams(0.1, 300) |
| `SetpointBox` | last written setpoint (stream thread -> logger thread) |
| `PoseLogger(arm, setpoints).start()`, `.latest()`, `.log()`, `.stop() -> PoseLog` | every RTDE packet: host stamp, controller timestamp, seq, actual, commanded, qd (same packet) |
| `PoseLogger.window(t0, t1)`, `.since(i0)` | mid-run reads, O(log n + window) / O(rows since i0); `.log()` is O(n) with the GIL held, after the run only |
| `PoseLog(host_t, ctrl_t, seq, actual, commanded, qd)` | arrays, (n,) / (n, 6) |
| `packet_report(log)`, `tracking_report(log, frames)` | dropped/missed packets; lag and tracking error |
| `stream_trajectory(arm, tcp_poses, *, fence, plog, setpoints, stop_event, limits=None) -> StreamResult` | mirrors `RobotArm.stream_poses` + stop_event + fence + non-raising settle |
| `ArmWorker(tcp_poses=..., arm=..., fence=..., plog=..., setpoints=..., limits=...)`, `.start()`, `.started`, `.stop_event`, `.join()` | stream on a daemon thread, exception re-raised on join |
| `FakeURArm(home_tcp, lag_s=0.115, noise_m, skew_ppm=30, drop_prob=0, ..., freeze_after_moves=None)`, `.inject_offset_m`, `.teleport(tcp)`, `.moves`, `.n_stop`, `.frozen` | 125 Hz packets into armctl's own `_StateBuffer`, pure-delay tracking; blocking `move_pose` (trapezoid, interruptible by `stop()`) |
| `MoveStep`, `MovePlan`, `move_time_bound`, `plan_duration_bound`, `validate_plan` | blocking-move phases (section 18) |
| `MoveSequenceWorker(arm, plan, frames=, env=, fence=, plog=, limits=)`, `.start()`, `.started`, `.box`, `.request_stop()`, `.sequence_done()`, `.finish()`, `.record()` | blocking moves on a thread + a monitor thread as the fence (section 18) |

```python
with arm_io.open_arm(None) as arm:            # None = fake; "192.168.1.12" = the UR
    sp = arm_io.SetpointBox(); plog = arm_io.PoseLogger(arm, sp).start()
    w = arm_io.ArmWorker(tcp_poses=frames.tcp_from_array(tr.p, tr.R), arm=arm, plog=plog, setpoints=sp,
                         fence=G.RuntimeFence(frames, env), limits=arm_io.default_limits()).start()
    res = w.join(tr.duration_s + 10); log = plog.stop()
```

### array_io
| name | what |
|---|---|
| `load_element_table()`, `load_channel_map(max_channels=None) -> ChannelMap` | geometry, boards, BadRx/BadTx, SyncLagCorr from liverArrayConfig.csv |
| `ChannelMap(element, xyz_m, board, sync_lag)`, `.rx_offset_s()` | stored rows |
| `TxGroup(elements, at_s, ct_s, focus_m=None, delays_s=None)` | one `fireAt` |
| `EventSpec(name, tx, rx_start_s, rx_duration_s, fs_hz, gain_db, trigger, trigger_at_s, realtime_marker, rx_apply_user_ac)`, `.n_samples`, `.validate()` | one pulse kind = one sync command |
| `interrogation_event(...)` | the current pig pulse (8 interleaved groups, every 8th element, own focus, 0-1.21 us apart, ct 0.4 us, 6 dB) + TTL |
| `iteration_layout(events, prf_hz) -> durations` | command durations so an iteration lasts 1/PRF |
| `segment_plan(events, n_iter_total, n_ch) -> (n_per, n_seg)` | bounded by board memory and host RAM |
| `build_program(t, name, events, prf_hz, n_iter)` | the only code that emits array commands |
| `TransducerSource(channels, use_power_supply=False, ps_voltage=None, ps_current=None)` | real array: `.connect()`, `.prepare(name, events, prf, n_iter)`, `.run_segment(name, poll) -> SegmentData`, `.abort()`, `.close()` |
| `SyntheticSource(channels, pose_at=None, realtime=True, seed=0, model=None)` | same interface; records from `synthetic` at the logged phantom state |
| `SegmentData` | `wfs[event] (n_iter, n_ch, n_samples) int16`, `board_t (n_pulses, n_ch)`, host anchors, pages, extra |

Segment sizing: per-channel partition = `MAX_RECV_MEM_ALLOCD / MAX_RX_DEVICES_PER_BOARD`
= 512 MiB / 8 = 64 MiB (client/defined_vals_and_macros.h:194, 323;
update_subsystem_default_settings_vals.h:1350-1356); the buffer counts as full within
`MAX_RECLEN x 2` = 64 KiB of the end (rcv_funcs.h:245-247); each record costs
`2 x n_samples + 36` B (preamble, structures.py:1480-1508). The liver client (ab200049,
2026-10-29) predates the 2026-11-10 fix for the hang when the buffer fills inside a loop,
so a segment uses at most `BOARD_FILL_FRACTION = 0.5` of the partition: ~40,000
iterations of the 400-sample interrogation event. Since revision 2 the session streams raw
records to disk, so only the board fill binds; the host-RAM limit
(`MAX_SEGMENT_HOST_BYTES`) applies only to in-memory segments (`segment_plan(...,
host_limit=True)`). The fill fraction is a conservative choice of mine, not a measured limit.

### synthetic
`SyntheticModel(ch_xyz, ch_sync_lag, tx_xyz, tx_ok, scatterers=None, fixed=None, seed=0,
apply_sync_lag=True, scale_event=None, n_scatterers=20000, active_radius_m=0.04, ...)`;
`.render(event, p (n,3), R (n,3,3), rng=None, noise=True) -> (n, n_ch, n_samples) int16`;
`.positions(p, R)`; `.tx_field(event, x)`. Any `EventSpec` renders (transmit subset, focus or
unsteered, extra delays, ct, own receive window and fs). Model and approximations in the
module docstring. Speed (revision 2 default, with the dense focal core): ~66 ms per pulse at
238 channels x 500 samples, measured before the 400-sample window (~2.1 k active scatterers), i.e. ~130 s for 2000 pulses (was ~46-52 ms
without the core); use `max_channels` / fewer scatterers in tests.

### runfile
`RunWriter(path, *, experiment, params, calibration, channels, devices)` (refuses an existing
path), `.begin_phase(...)`, `.add_segment(phase, seg)`, `.end_phase(phase, stream_result, **attrs)`,
`.write_arm_log(log, frames, report)`, `.close(aborted, reason)`; `new_run_path(experiment, tag)`;
`git_info(repo)`; `versions()`. Reader: `RunFile(path)` (context manager) with `.params`,
`.devices`, `.git`, `.calibration`, `.channels`, `.phase_names`, `.phase(name) -> PhaseView`,
`.arm_log() -> dict`; `PhaseView.wfs(event, sel)`, `.wfs_dataset(event)` (lazy),
`.events`, `.event_names`, `.event_index`, `.iteration`, `.segment`, `.board_t`, `.marks`,
`.pulse_indices(event)`, `.table("segments"|"pages"|"extra"|"trajectory")`, `.reference_phase`.

```python
with runfile.RunFile(path) as rf:
    test = rf.phase("test"); w = test.wfs("interrogation")          # (n, 238, 400) int16
    ref = vpets.make_reference(rf.phase(test.reference_phase).wfs("interrogation"))
```

### sync
`fit_board_clocks(board_t, board) -> {ref_board, fits, ref_t, spread_s}`;
`fit_array_to_host(ref_t, first_pulse, host_t_before, host_t_after, start_latency_s) -> LinearFit`;
`fit_controller_to_host(ctrl_t, host_t) -> LinearFit` (lower envelope);
`lower_envelope(x, y, window)`, `least_squares(x, y)`; `interp_pose(tq, t, p, rotvec)`;
`align_phase(run, phase, start_latency_s=None, result_latency_s=None) -> Aligned` (None = the
latencies stored in the run file) with `.pulse_host_t`,
`.p_m`, `.R` (logged phantom state at each pulse), `.arm_host_t`, `.report` (fit summaries,
residuals in ms), `.for_event(k)`.

```python
al = sync.align_phase(rf, "test")
truth = vpets.truth_moved(*al.for_event(0)[1:], tol_m=0.25e-3, tol_rad=np.deg2rad(0.1))
```
Accuracy: board-to-board and controller-to-host are fitted from thousands of points
(synthetic: < 1 ms end to end). Array-to-host rests on `START_LATENCY_S`, which is
unmeasured (open question 1).

### vpets
`sq_distance(wfs, ref) -> (n,)` (int64); `distance_matrix(wfs)` (exact via float64 Gram);
`medoid(wfs)`; `upper_cluster_threshold(d, k)`; `Reference` (`.wf`, `.index`, `.set_idx`,
`.d_set`, `.threshold(k)`); `make_reference(wfs, set_idx=None)`; `make_references(wfs, groups)`;
`scores(wfs, refs) -> (n, n_refs)`; `classify(scores, refs, k) -> (n, n_refs) bool`
(matches reference j); `confusion(pred_moved, truth_moved)`; `sweep_k(scores, refs, ks, truth)`;
`threshold_at_specificity(score, truth, spec)`; `metrics_at_specificity(score, truth, spec)`;
`truth_moved(p_m, R, tol_m, tol_rad, p_ref=None, R_ref=None)`. "Moved" is the positive class.
The reference/threshold arithmetic reproduces resp_gating_host.py:169-205 (tested against a
verbatim re-implementation).

### session
`PhaseSpec(name, role, trajectory, events, prf_hz, reference_phase="", mode, move_plan=None)` (`.move_mode`, `.acq_duration_s`);
`Devices(arm_host=None, real_array=False, use_power_supply=False, ps_voltage=None, ps_current=None, n_channels=None, seed=0)`;
`add_device_args(parser)`, `devices_from_args(args)` (supply needs `--array`, V, A and a typed `ENABLE`);
`run(experiment, phases, devices, calibration_path, out_path=None, params=None) -> path`;
`plan(phases, n_ch)`; `pose_provider(plog, frames)`; `SigintGuard`.

`run` refuses before touching any device when the calibration is missing/invalid, is a
dry-run file with a real arm, or names another robot host; when a phase does not start and
end at home; when any trajectory fails `validate_trajectory`. Then: connect array, upload all
loops, connect arm, preflight, start logger, servo slowly to home if within 5 mm / 2 deg
(else refuse), and for each phase: re-validate against the measured pose, prompt (real arm),
start the stream, run the segments back to back, write each, wait for the stream. Ctrl-C:
stream stopped, array execution ended, file closed with `aborted = True`.

## 4. Writing an experiment script

```python
"""exp1: motion regimes. Plain driver script; constants at the top."""
import argparse
import numpy as np
from common import array_io, config as C, geometry as G, session

PRF_HZ     = C.PRF_FAST_HZ                    # Hz
DIST_M     = C.EXCURSION_M                    # m
AXIS_A     = (0, 0, 1)                        # acoustic axis

def main():
    ap = argparse.ArgumentParser(); session.add_device_args(ap); args = ap.parse_args()
    ev = array_io.interrogation_event()
    tr = G.excursion(AXIS_A, dist_m=DIST_M, repeats=C.N_REPEATS)
    phases = [session.PhaseSpec("reference", "reference", G.excursion(AXIS_A, dist_m=DIST_M, repeats=C.REF_CYCLES), [ev], PRF_HZ),
              session.PhaseSpec("test", "test", tr, [ev], PRF_HZ, reference_phase="reference")]
    print(session.run("exp1_axial", phases, session.devices_from_args(args), args.calibration, args.out))

if __name__ == "__main__":
    main()
```
Dry run (fake arm, synthetic array, nothing physical):
```
~/.venvs/vpets_in_vitro/bin/python session_calibration.py --dry-run --yes --offset-mm 0 0 200 --out /tmp/cal_dry.json
~/.venvs/vpets_in_vitro/bin/python exp1.py --calibration /tmp/cal_dry.json --channels 32
```
Real: `--robot-host <ip>` (needs a real calibration for that host) and/or `--array`
(cold); add `--power-supply --ps-voltage V --ps-current A` only with Joseph's permission for
that run. The fake arm runs in wall time, so a dry run lasts as long as the motion.

## 5. Defining a new pulse kind (exp4)

No edit to `common/` is needed: build an `EventSpec` and put it in the phase's event list.
Every event receives on all usable elements; its records land in `wfs/<name>`.

```python
from common.array_io import EventSpec, TxGroup, load_element_table
el = load_element_table()
sub = np.flatnonzero(np.linalg.norm(el["xyz_m"][:, :2] - [0.05, 0.0], axis=1) < 0.02)   # a sub-aperture
speckle0 = EventSpec("speckle_0",
                     (TxGroup(tuple(sub), at_s=0.0, ct_s=0.3e-6, focus_m=(0.0, 0.0, 0.0)),),   # or focus_m=None,
                     rx_start_s=170e-6, rx_duration_s=50e-6, fs_hz=5e6, gain_db=6.0)          #    delays_s=(...)
events = [array_io.interrogation_event(), speckle0]       # one iteration; durations from iteration_layout
```
- `focus_m` -> `fireAt(loc=..mm)`; `None` -> `fireAt(memidx=0)` (zero phase delay);
  `delays_s` -> `setAberrationCorrectionDelays` for those elements (untested), with
  `dont_apply_user_ac=True` unless `rx_apply_user_ac`. Groups in one event must not overlap.
- `iteration_layout` raises if the events do not fit in 1/PRF; the boards add ~90 us per
  receiving command (intercommand-budget-retune finding), visible in the board stamps.
- `segment_plan` accounts for every event's record size.
- The synthetic model renders the event as defined; check timing against the focal echo
  (~2 x 0.142 m / 1482 m/s = 192 us after the fire).

## 6. Run-file schema

See `common/runfile.py` docstring (authoritative). Root attrs: schema, experiment, git
commits + dirty flags of sukesChip / armctl / treatment_script, package versions, params,
devices, array_info, aborted. Groups: `/calibration` (JSON as used), `/channels`,
`/phases/<name>/{wfs/<event>, event_index, iteration, segment, board_t, segments/, pages/,
marks, extra/, trajectory/}`, `/arm_log/{host_t, ctrl_t, seq, actual_tcp, commanded_tcp, qd,
p_m, rotvec}`. Pulses are in firing order; `wfs/<event>` row i is iteration i. The reference
set of a test phase is the phase named in its `reference_phase` attribute. Raw values only;
`sync` derives the time base.

Stall diagnostics (always written; absent in older files). `/arm_log/logger_lag_s` (n,) float32:
per row, logger copy time minus host_t (= `arm.get_state_age()` at the copy). armctl exposes
neither the packet's age at publish nor RTDE's skipped-packet count publicly, so skips are read
from ctrl_t steps (`packet_report`). `/diagnostics/main_loop_stalls/{host_t, dur_s}`: every
array `run_segment` pump-loop iteration longer than `config.LOOP_STALL_S` (20 ms; first
`LOOP_STALL_MAX` kept, attrs `n_total`, `n_iterations`, `max_s`), written even for aborted runs.
An arm-log host_t gap that overlaps a main-loop stall points at the whole process; a gap with
the main loop running points at the arm path alone.

Exp 1 staircases (resolution): reference phase = `REF_STILL_S` hold at home (trajectory_meta kind
`reference_still`, live: `live_reference` = medoid of that stationary set, `d_set` = the other
pulses' distances = idealised noise floor); test = the steps (live: `live/` only); live runs end
with a phase `drift` (role `config.ROLE_DRIFT`, mode "live", kind `drift_still`, `DRIFT_STILL_S`
at home) whose interrogation waveforms are fetched as a raw phase (`PhaseSpec.kind` = "raw":
`wfs/interrogation`, `board_t`, segments; no `live/`), `reference_phase` = "reference". Params
`exp1.ref_motion` ("still" | "excursion" | "staircase"), `ref_still_s`, `drift_still_s`,
`drift_phase`; exp1_analysis picks the threshold rule from `ref_motion` (noise floor
mean + k std for "still", upper cluster otherwise; absent = old file = upper cluster).
view_data browses the drift phase and scores it against the live reference. A still reference
and the drift phase carry the phase attr `settle` (JSON `{"settle_s", "t0", "t1"}`, host
perf_counter): the arm was still at home with nothing commanded over that bracket, before the
phase's recording started (`exp1.still_settle_s`, `exp1.settle_s` per phase). With `STAIR_MODE`
"sweep" the test phase's trajectory_meta is kind `sweep` (section 19).

## 7. Calls this layer depends on that have NOT run on hardware

Array (sukesChip, liver): the whole `TransducerSource` path has never run anywhere; it
mirrors BENCH:96-113 and TF:121-136. Specifically untested here or upstream:
- `after_loop` with several acquiring sync commands per iteration (pulse order assumed
  iteration-major; `_assemble` checks each record's length against its event and logs a
  mismatch) and with records of different lengths in one loop.
- `fireAt(memidx=0)` on liver (presence-only flag); `setAberrationCorrectionDelays` + 
  `beginDataAcq(dont_apply_user_ac=True)`; `transfer_data=["now", "after_loop"]` (realtime marker).
- `setTrig` physical edge (instruction list verified, never scoped; triggers finding).
- Paged bulk transfer on liver (verified on ICH only); `onBulkSave` overridden to a no-op.
- `endCurrentExecutionAndGenerateCommandCompletionEvent` as the abort path (used by the
  robot-arm-control bridge; not by the pig scripts).
- `executeCommand(return_now=1)` + `pumpEvents` loop with an after_loop program (the bridge
  ran it with realtime programs).

Arm (armctl, UR5 CB3): servo rotation (never run), speeds above ~20 mm/s, streams longer
than ~15 s (hw_checkout.py covers these three); everything in section 18 (blocking
`move_pose` through these scripts, its settle, `stop()` of a move in flight from another
thread, the approach home as a movel); read-only connect while jogging
(session_calibration.py); `arm._states` private buffer reads from a second thread; stop
from the main thread during a worker stream; behaviour of the controller timestamp vs
host receipt (fit assumed linear).

## 8. Deviations, workarounds, library problems

- Commanded pose per packet = the setpoint this process last wrote before the packet's
  host receipt; the controller's own `target_TCP_pose` is not in armctl's RTDE recipe.
- `stream_poses` is not used: its base-class `settle()` raises MotionError on good streams
  (1e-3 rad/s below qd noise) and it has no stop_event. `arm_io.stream_trajectory` mirrors
  it (core/base.py:147-172) with a warning-only settle (5e-3 rad/s, 8 packets).
- armctl has no public per-packet (state, stamp) read: the logger reads `arm._states`
  under its condition variable. A public `wait_state()` in armctl would remove this.
- The default after_loop `onBulkSave` writes `outdata<N>.npz` next to `sys.argv[0]`;
  the recorder overrides it to a no-op and copies each page in `onData`.
- sukesChip's ctypes structures emit `_pack_` DeprecationWarnings on Python 3.14
  (filtered in pytest.ini). treatment_script/CLAUDE.md 5 names `/usr/local/bin/python3.12`;
  that interpreter has no armctl, so this folder uses the venv (decisions).
- `phase` (reference/test) vs `segment` (bounded acquisition): the brief used "segment"
  for both; this layer separates them.

Deltas from `scout_array.md` (claude-docs now at a9a41a6, 2026-11-11): liver runs
tx-subcmds gateware FW_20261027 + client ab200049 since 2026-10-29 (`subFireAt`
available; scout said unconfirmed); receive records carry the 2 x SyncLagCorr offset
(2026-11-04); after_loop buffer-full flush hang (fix 2026-11-10, bench only, not on liver);
background transfer has now run on the 46-board ICH array (not liver); realtime
full-waveform rates on liver rose to 133-183 Hz at ~700 samples after the 2026-10-20
credit-chain fixes, from a LINUX host (the ~20 Hz figure was macOS, 2026-10-09);
element 17 (board 7) shows no transmit transient and is not masked (it is in the
238 stored channels).

## 9. Open questions

1. (Revision 2: hw_checkout.py "latency" now estimates it from data; still unmeasured on hardware.)
   Array-to-host time: `START_LATENCY_S` (executeCommand -> first fire) is unmeasured, so
   pulse times on the robot clock are only as good as that guess (likely several ms). Fix
   with the one-time TTL validation (TTL into something on the host clock), or use the
   untested `realtime_marker` events, or switch to realtime transfer now that liver ran
   ~150 Hz realtime from Linux. Which?
2. Transfer gaps: each segment ends with a bulk transfer at ~37 MB/s (~13 s for 20 s of
   100 Hz data) during which nothing fires; multi-segment phases have gaps. Keep phases to
   one segment, try `beginBgDataTransfer` (ran on ICH, not liver), or go realtime?
3. Rotation excursion defaults (`ROT_EXCURSION_RAD`, `ROT_SPEED_RAD_S`) are placeholders;
   "2.25 cm at 25 mm/s" does not translate to a rotation.
4. Which physical direction is the liverArrayConfig.csv +X axis in the tank? The lateral
   taught jog must follow it, or exp4's element geometry is mirrored/rotated.
5. TCP -> phantom-point offset: entered from a mechanical measurement. A pivot (4-point)
   calibration could be added if the mount is hard to measure.
6. Staircase semantics: cumulative levels visited in order (current) or each step from home
   and back?
7. Element 17: exclude from stored channels? Is the 50 % board-fill margin acceptable, or
   is the liver client getting the 2026-11-10 flush fix?
8. Logger misses: heavy main-thread work (page copies, HDF5 writes, synthetic rendering)
   can make the logger miss a packet (reported in `packet_report`, ~<1 % in tests); and in
   the extreme could starve the armctl heartbeat. Acceptable, or move writing to a
   separate process?

## 10. Revision 2: acquisition modes (decisions "REVISION 2")

Each motion is run twice along the identical commanded path: once LIVE (the method as used
in vivo: interrogation pulse only, the boards return norms) and once RAW (every waveform of
the interrogation and speckle events, streamed to disk).

### Modes in the layer
- `config`: `MODES`, `MODE_LIVE`, `MODE_RAW`, `LIVE_PRFS_HZ = (100, 10)`,
  `RAW_FAST_HZ = 50` (lower it if the hardware cannot keep up), `RAW_PRFS_HZ = (RAW_FAST_HZ, 10)`,
  `LIVE_REF_RULE = "medoid"` ("home_medoid" alternative, `LIVE_HOME_TOL_M/_RAD`),
  `LIVE_REF_MAX_PULSES`, `RESULT_LATENCY_S`, `TX_DEAD_ELEMENTS`, `RAW_PAGE_BYTES_CH`.
- `events.event_list(prf_hz, mode, speckle=None)`: live -> `[interrogation]`; raw -> interrogation
  + `speckle_events.build(prf_hz)`. `events.rates(mode)`. `full_event_list` unchanged.
- `session.PhaseSpec(..., mode="raw"|"live")`. A live phase with role "reference" runs
  `array_io.build_live_reference_program` (TF:116-152): a loop of reference pulses buffered and
  fetched (saved like any raw phase), then one realtime pulse whose `host_data_ops` makes the
  host choose the reference (`session.reference_chooser`: rule from `Devices.live_ref_rule`,
  medoid by blockwise int-exact Gram, logged pose estimated and always recorded) and load it
  with `setLongtermRefWf(0, index, reclen)` + the manual resume (RGH:152-167, 201-202). A live
  "test" phase runs `build_live_test_program` (TF:216-243 without the gate): ch op 6 + board op 0,
  `return_data_type="ch_vals,board_val"`, `host_data_ops`, `transfer_data="now"`, no
  waveforms; `onDataProcRes` stamps each result's arrival (perf_counter). A live test's
  `reference_phase` must be the most recent live reference phase (the boards hold one).
  `after_loop` + `host_data_ops` (refused by the backend) and the multi-reference board ops
  are not used.
- Synthetic: the same kinds; live results come from `array_io.board_norms` (exact int64 per
  channel cast to float32 at f[RXRegIdx], float32 board sum at f[8], as the client does) on
  rendered records that are not stored; results "arrive" `SYN_RESULT_LATENCY_S` after the fire.
  Tests show the live score equals `vpets.sq_distance` on the same pulses to float32 rounding.
- Raw mode: `session.run` passes `RunWriter.pulse_sink(phase, events)` to `run_segment`;
  each fetched page (real: per WRITE_CHUNK_PULSES block inside onData; synthetic: per rendered
  block) is written straight into the HDF5 file. The real source sets
  `HISTO_BULK_PAGE_BYTES = RAW_PAGE_BYTES_CH` (4 MiB/channel) so the SDK's own page copy stays
  ~1 GB on this 18 GB host (default page ~16 MB/channel -> ~4 GB copies).

### Run-file additions (schema /2; /1 files still read)
Root `timing` (assumed `start_latency_s`, `result_latency_s`; synthetic also the true values).
Per phase `mode`, `trajectory_sha256`. Live test phases: `live/{host_t, pls_n, board_vals
(n, n_boards, 10) float32, ch_vals (n, n_ch) float32, score (n,) float64}`, no `wfs`.
Live reference phases: their waveforms as usual plus `live_reference/{wf, set_idx, d_set}` and
attrs `index, rule, n_set, subsampled, n_candidates, p_m, rotvec`. Reader: `PhaseView.mode`,
`.trajectory_hash`, `.live`, `.live_reference`; `RunFile.timing`.

### Pairing runs
`runfile.paired_tag(motion_id, mode, prf_hz)`, `paired_run_path(experiment, motion_id, mode, prf_hz)`
(e.g. `exp1_axial_r1_live_100hz_101502.h5`), `parse_paired_name(path, experiment=None)`,
`check_pair(path_a, path_b)` (phase-by-phase `trajectory_sha256` comparison, modes);
`geometry.trajectory_hash(tr)`. The analysis must still compare the two LOGGED paths.

### Scoring helpers
`vpets.make_reference(wfs, set_idx=None, candidates=None, max_n=REF_MAX_PULSES)` is now blockwise
over channels (`CH_BLOCK`), reads h5py datasets, subsamples evenly above `max_n`, and with
`candidates` restricts the reference to them ("home_medoid"). `home_candidates(p, R, tol_m,
tol_rad)`, `reference_pose(ref, p, R)`, `choose_reference(wfs, rule, p, R, ...)`,
`reference_from_live(phase.live_reference)` (a `Reference` whose `d_set` is the host-computed
reference-phase distances, so `classify`/`sweep_k` apply to `live["score"][:, None]`), and
`sweep_k_scores(score, d_set, ks, truth)`. `Reference` gained `rule`, `n_candidates` (defaulted).

### Timing
`sync.align_phase` reads the assumed latencies from the file (`file_timing`). Raw phases: board
clocks -> reference board -> host through ALL raw phases' segment anchors of the run
(`fit_run_array_to_host`); the skew is fitted when the anchors span >= 5 s, else slope 1 with
`LinearFit.bound_s` = 100 ppm x span (reported as `bound_ms`). Live test phases: per-pulse
host arrival minus `result_latency_s` (real per-pulse host times). `sync.estimate_time_offset(
pulse_t, score, arm_t, p, R)` recovers the remaining offset from the data (correlation of the
score with a saturating model of the logged motion; jackknife std); on synthetic runs with a
25 ms true latency and 0 assumed it returns 23.5 +/- 2.7 ms. hw_checkout.py "latency" uses it.

### Other changes
- `session.run` creates the output folder, refuses an existing file and opens the run file
  (marked aborted until the end) BEFORE any device connects.
- Synthetic: pulses are rendered at their actual fire time (command offset + first group's
  `at_s`); default phantom adds a dense core (`SYN_CORE_PER_CM3 = 20` within 20 mm of the focus,
  ~25 per cm^3 there); `Devices.channel_set="rim"` / `--channel-set rim` keeps all 56 rim-cluster
  elements (`array_io.rim_cluster_elements`, same rule as speckle_events) before filling evenly;
  `Devices.elements` / `load_channel_map(elements=...)` takes an explicit list.
- Synthetic focal speckle (third pass): `SYN_FOCAL_PER_CM3 = 1500` within `SYN_FOCAL_RADIUS_M = 4 mm`
  of the focus (~400 scatterers, ~4 per 2.5 mm^3 focal resolution cell at 750 kHz; rationale in
  config). Under a 0.5 deg pivot the receive-focused focal signal of a full-aperture event changes
  0.036 vs 0.61 / 0.60 for the pre/post-focal records (0.53 / 0.50 / 0.53 for a 0.1 mm translation);
  render 66 -> 75-78 ms per pulse at 238 ch x 500 samples (the old window). `--channel-set rim` with `--channels`
  below 56 is refused by `devices_from_args`.
- Calibration optional keys `phantom_sound_speed_m_s`, `speckle_t_sys_s`, `tx_dead_elements`
  (default (17,)); `calibration.tx_dead(cal)`, `ChannelMap.tx_dead`, `ChannelMap.reg_idx`. The
  synthetic source does not transmit from dead elements.
- `Devices.start_latency_s` (assumed, written to the file), `syn_start_latency_s` (true,
  synthetic); flags `--channel-set`, `--assumed-start-latency`, `--live-ref-rule`.
- Fake arm: noise-free joint-speed proxy (it settles); a missed settle on the fake logs at debug.
- hw_checkout.py: steps `reverb`, `live_check`, `latency`; `--power-supply --ps-voltage
  --ps-current` with a typed ENABLE for the array steps.

### Segment length and transfer per mode (estimates: 37 MB/s bulk, 50 % board fill)
| mode, PRF | events | iterations per segment | acquisition | wire bytes | transfer | duty |
|---|---|---|---|---|---|---|
| raw 50 Hz | 10 | 3,916 | 78 s | 8.7 GB | ~236 s | 25 % |
| raw 10 Hz | 14 | 2,816 | 282 s | 8.7 GB | ~236 s | 54 % |
| live reference | 1 | up to 32,356 | (reference only) | | | |
| live test | 1 | unbounded (numbers only) | | | | |
A raw phase longer than one segment has transfer gaps of minutes; keep raw phases to one
segment or lower `BOARD_FILL_FRACTION` x duration. Disk at an assumed 400 MB/s: ~19 s per segment.

### What experiment authors must change
Nothing breaks: all 110 previous tests and tests/test_exp1..4 pass unchanged. To use the modes:
build each motion twice with `PhaseSpec(..., mode=...)` and `events.event_list(prf, mode)` at
`events.rates(mode)`, name the runs with `runfile.paired_run_path`, and in analyses read
`phase.mode` / `phase.live` / `phase.live_reference`. Optional clean-ups: drop the private
Gram-by-blocks copy (exp1) and REF_MAX_BYTES subsampling (exp3) in favour of
`vpets.make_reference(..., max_n=)`; drop the explicit `C.SYN_START_LATENCY_S if synthetic else
C.START_LATENCY_S` (align_phase now reads the file); exp4 can take dead elements from
`calibration.tx_dead(rf.calibration)` / `ChannelMap.tx_dead` and use `--channel-set rim`.
Numbers in dry runs change because the default synthetic phantom is denser and pulses are
rendered at their fire time.

### Not verifiable without hardware (additions)
The whole live path: `host_data_ops` dispatch of the identify pulse in onData, `setLongtermRefWf`
+ manual resume from our callback, `onDataProcRes` per pulse at 100 Hz on this Mac, the
RXRegIdx -> f[] slot mapping (hw_checkout live_check verifies it), `"raw_wf,ch_vals,board_val"`
(live_check only); the board buffer still holding the reference loop when the reference is
loaded (the pig relies on it); `HISTO_BULK_PAGE_BYTES` paging on liver; HDF5 write speed while
pages arrive; the result latency (`RESULT_LATENCY_S` = 2 ms, from a Linux-host finding).

## 11. Safety model (fourth pass; read before any hardware run)

**What must be typed, and when** (anything else, Enter, `n`, EOF aborts; nothing moves or fires):
| prompt | word | when |
|---|---|---|
| calibration summary (date/age, robot, mount, tool offset, home pose, envelope, clearance) | `confirm` | every invocation with a real arm, before any device connects |
| approach home (only if 0.2-5 mm / <2 deg away) | `go` | before the slow servo approach |
| each phase / each checkout motion | `go` | before that motion; the arm is at home |
| HV output | `ENABLE` | once per run (per hw_checkout invocation), just before the first HV acquisition |
| guided axis check moves / save calibration | `go` / `write` | session_calibration.py |

**Refusals before any device:** calibration missing, invalid, a dry-run file with a real arm, another
robot host, not from today (`CAL_MAX_AGE_DAYS = 0`; `--allow-old-calibration` overrides, the
summary is still confirmed), axes not confirmed by the guided move (`axes_confirmed`); envelope
fields outside the hard caps (config `HARD_MAX_*`: excursion 50 mm, rotation 15 deg, speed 50 mm/s,
15 deg/s, accel 0.5 m/s^2, 90 deg/s^2, TCP 100 mm, fence margin 5 mm / 2 deg, tracking error 10 mm,
clearance 5-200 mm: rejected, never clamped); a trajectory outside the envelope (incl. clearance:
the phantom point never goes below z = -(clearance - 5 mm)) or ServoLimits; ct >= 2 us without
`--allow-high-ct`, ct >= 3 us always; an existing output file; a second real-device run in the
same process (one run per invocation; loops only with fakes). `--calibration` has no default.

**When HV is live:** `TransducerSource.connect` connects the supply and sets V and I with the
output OFF. `session.run` turns the output ON (`hv_on`) only after every check and prompt, with
the arm at home, immediately before the phase's first segment (the arm stream starts right after),
and OFF (`hv_off`) as soon as the last segment of that phase (including its bulk transfer) has
returned; again in every `finally`, before any file writing. hw_checkout does the same around
each acquisition. The sukesChip atexit / Ctrl-C handler also disables it.

**Ctrl-C:** the first press stops the stream, ends the array execution, turns HV off and raises
`session.RunAborted` (a KeyboardInterrupt carrying the partial file) after cleanup, so a caller's
loop cannot start the next run. A second press stops the arm and HV directly and hands over to
the Transducer's own handler.

**What the fence catches:** every commanded target and the newest measured packet against the
envelope (+ margins), the tracking error, the clearance; a measured packet older than
`POSE_STALE_S` (150 ms) or a dead pose logger stops the stream. ServoGuard step limits.
Blocking-move phases (section 18): each move validated from the measured pose before it is
sent; a monitor thread runs the same measured, stale and logger checks every 4 ms, with the
tracking error taken against the commanded segment, and halts with `arm.stop()`.

**What it cannot catch (the operator must check by eye):** a calibration that is wrong but
self-consistent: a reversed axis (guarded by the guided axis check), a wrong tool offset (the
"fixed" phantom point swings ~2 L sin(theta/2); run `hw_checkout --steps pivot_offset`, and watch
the first pivot), a wrong clearance value, obstacles, the phantom corners (the fence watches the
phantom POINT only), cables, water level, and anything that changed since calibration.

## 12. Checkout steps (`hw_checkout.py --steps <name>`; JSON in `checkout/<ddMonyy>/`)

| step | flags | measures (reported number) | sets |
|---|---|---|---|
| arm_packets | `--robot-host H --hardware --calibration F` | RTDE packet loss, receipt jitter (ms) | nothing (logger sanity) |
| arm_axes | same | guided 3 mm +z / +x moves, operator-typed directions | re-teach if mismatch (`axes_confirmed`) |
| arm_rotation | same | pivot tracking lag (ms), TCP swing, phantom-point drift | `config.TRACKING_LAG_S` |
| arm_speed | same | lag and max tracking error (mm) at 5-25 mm/s | envelope `max_tracking_error_m`, `max_speed_m_s` |
| arm_long | same | 30 s stream: packet loss, settle | nothing (long-stream sanity) |
| array_cold | `--array` (no robot, no supply) | board period (ms), cross-board spread (ms), ADC noise RMS | nothing (board/stamp sanity) |
| trigger | `--array` | pulses sent vs TTL edges counted on a scope | nothing (TTL wiring) |
| transfer | `--array` | raw after_loop of the full raw event list: transfer s, MB/s | `config.BULK_RATE_BYTES_S` |
| live_check | `--array` | board vs host norms, per channel/board (rel. diff ~1e-7) | confirms the RXRegIdx -> f[] mapping |
| array_hv | `--array --power-supply --ps-voltage V --ps-current A` | focal-echo RMS over late RMS (dB), clipped samples | `config.INTERROG_CT_S`, `INTERROG_GAIN_DB` |
| reverb | same | quiet time after a rim-cluster transmit (us) | `speckle_events.DELTA_EV_S` |
| latency | `--robot-host H --hardware --array --power-supply ... --calibration F` (alone) | start latency (ms) +/- std; refuses on noise | `config.START_LATENCY_S` |
| pivot_offset | same (alone) | focal-region axial shift (mm), correlation (UNTESTED) | re-measure `tcp_to_phantom_point` if flagged |
On hardware run one group (arm / array / one combined step) per invocation; `--list` prints the table.

## 13. Pig scripts as refactored 2026-11-13 (re-verified)
The commands now live in `pig/17_19Nov2026/treatment_funcs.py` (TF): interrogation constants
TF:686-711, reference loop + identify TF:116-152, gate TF:192-243; setup in
TREATMENTScript_20261117.py `setup()` (TS:50-84). Citations in the layer use TF/TS accordingly.
Differences between the pig code and this layer (all deliberate unless noted):
- receive start: pig `RESP_GATING_T_ACQ = 150 us` (TS:41); here `RX_START_S = 120 us`, 80 us long for every event (this study's choice, adjustable);
- pig `setup()` enables the supply at connect; here only around acquisitions (section 11);
- pig `setup()` no longer calls `clearStartupErrorMsgs`; this layer still does (BENCH:102);
- pig gate = while loop + `breakLoopIf` + host reply; live test here = plain for loop, no reply (no gate);
- pig interrogation command has no `setTrig`; here a TTL per interrogation pulse (decisions);
- pig `identifyRefWf` reads the saved npz and `os.remove`s it; here the pages are kept in memory
  and saved to the run file (nothing deleted).

## 14. Fifth pass (re-check fixes)
- session_calibration.py: after the lateral teach the operator jogs back to HOME on the pendant;
  the pose is measured and the script re-prompts (showing the distance) until it is within
  `HOME_TOL_M` / `HOME_TOL_RAD` of the taught home; only then does the guided axis check approach
  home. Any refusal prints "NOT SAVED: ..." and exits 1 (no traceback). The dry run uses ONE fake
  arm for teaching and checking (it is never reset to home), so this sequence is exercised.
- The supply output is forced OFF right after `connectToPowerSupply` (it does not reset the
  output, SC arrayServer.py:3207) and its state is printed; hw_checkout uses the same path.
- hw_checkout: arm_rotation / arm_speed / arm_long require `axes_confirmed`; a calibration dated in
  the future is refused.
- Phantom corners: optional calibration `phantom_corners_m` (8 offsets in A at home relative to
  the phantom point, `calibration.corners_from_box(size, centre offset)`) and
  `phantom_face_toward_array`, asked by session_calibration.py (no default; 'unknown' allowed).
  When present, trajectory validation and the fence limit the NEAREST corner's approach toward the
  array to min(max_excursion z, clearance - CLEARANCE_MARGIN_M); when absent, the calibration
  summary shown before every real-arm run warns that corner clearance is NOT checked.

## 15. Master script `run_vpets.py` and the settings mechanism
- **Edit and run** `run_vpets.py`: SETTINGS (every user-set constant, with units) at the top, then
  `RUNS()` (every action on one commented line: calibration, each hw_checkout step, every
  exp1-4 regime/condition x mode x rate, the analyses, `live_view()` / `view_data()` placeholders).
  Uncomment, run. `--print-settings` lists every setting and the module that consumes it.
  legacy_pivot (former exp3) match lines carry `match_mm=` (one lever arm per line, passed as `--match-mm`), since real
  devices allow one unit per invocation; omitting it, giving it on another condition, or giving a distance not in
  `LEGACY_PIVOT_MATCH_DISTANCES_M`, is refused.
- **Dispatch:** for each entry the master prints the command, output folder, planned raw size
  (refuses if free space < 1.2 x planned + 5 GB) and, for exp1, the script's own `--plan`; asks
  `go` / `s` / `q`; runs the entry as its own process with the terminal passed through (the
  child's `confirm` / `go` / `ENABLE` prompts reach the operator; the master never answers them);
  reports exit status and new files; a non-zero exit stops the queue unless `continue` is typed.
  Ctrl-C reaches the child (same process group); the master waits 30 s for its cleanup, then
  terminates/kills it, and stops. All device flags False = dry run (children get no hardware
  flag; session_calibration and hw_checkout get `--dry-run --yes`, fakes only). `SAVE_ROOT` must
  exist (no fallback to the internal disk).
- **Settings:** the master writes `settings_<HHMMSS>_<entry>.json` next to the run output and
  passes its path in `VPETS_SETTINGS`. `common/settings.py` holds REGISTRY (setting -> module,
  constant, type, range). `common/config.py`, `common/speckle_events.py`, `common/events.py`, the
  four acquisition scripts and the four analyses call `settings.apply(globals(), "<module>")`
  once after their constants; unknown names, wrong types and out-of-range values raise
  `SettingsError`. Hard caps are not in REGISTRY. Without the variable nothing changes. `session.run`
  stores `params["settings"] = {"path", "settings"}` in every run file. The master also sets
  `SAVE_DIR` per entry (`<SAVE_ROOT>/expN` or `/checkout`), which is how run files reach the drive.
- **Drive layout** (`SAVE_ROOT`):
  `calibration/calibration_<ddMonyy>.json` (+ settings JSON), `checkout/<ddMonyy>/<step>_<HHMMSS>.json`
  (+ combined-step run files `hw_checkout_*.h5`), `expN/<ddMonyy>/<expN>_<motion>-<hash>_<mode>_<prf>hz_<HHMMSS>.h5`
  with the analysis output in `expN/<ddMonyy>/data/...` and the settings JSONs beside the runs.

## 16. Utilities
- `live_view.py`: live receive view for setting up. Fires one of the experiments' events
  (interrogation, rim0-7, full) repeatedly with realtime transfer and shows BasicPlotter's
  element x time image, peak / clipped / largest-echo time, and the VPETS distance to a
  reference captured with r (one pulse) or c (medoid of N + upper-cluster threshold), with an
  in/not-in-reference indicator. Without --array: synthetic. --array: cold. Supply: --array
  --power-supply --ps-voltage --ps-current + ENABLE; output on only while the loop runs, off on
  every exit. Rate <= 30 Hz. Support code in `common/live_view_io.py` (uses the private
  `array_io._emit_event` and swaps `array_io._make_recorder_class` during connect). UNTESTED on
  hardware: BasicPlotter with realtime data on this Mac, the stop sequence, the rate.
- `view_data.py <path>`: run file -> summary + waveform browser (lazy, one pulse per read), score
  timeline with logged translation/rotation, logged path; folder -> table of runs with pairing
  (`--open N`); checkout JSON/folder -> readable results + curves. `--summary` prints only.
  Read-only.
- From `run_vpets.py`: `live_view(...)` takes live_view.py flags and follows REAL_ARRAY /
  USE_POWER_SUPPLY (never the arm); `view_data("exp1".."exp4" | "checkout" | path)` opens today's
  folder on the drive or the given path.

## 17. Stated array axes (`session_calibration.py --axes-base=ZDIR,XDIR`)
- Alternative to the axial/lateral teach: array +z and +x given as robot-base directions (`+x -x +y -y
  +z -z`, different base axes; validated before connecting). Only HOME is recorded; `axial` /
  `lateral_x` are home translated by `STATED_JOG_M` along those directions, so `axes_from_taught`
  returns them exactly for any TCP offset and `validate` is unchanged. `=` form because argparse
  reads a bare `-y` as a flag. Master: `CAL_AXES_BASE`.
- Optional keys `axes_source` ("taught" / "stated") and `axes_base`; files without them still load
  and the summary says "source not recorded". The guided axis check and `axes_confirmed` are unchanged.

## 18. Blocking-move staircases (exp1 `STAIR_MOVE_MODE = "move_pose"`; the default is `"servo"`. Run once on the arm with the synthetic array, 14 Nov 2026; never with the real array)

Operator decision: exp1's stepped runs use blocking `move_pose` instead of servo streaming;
`"servo"` stays selectable (`EXP1_STAIR_MOVE_MODE`) for the at-rest jitter comparison. Other
regimes and experiments stream as before.

- **Phases.** `PhaseSpec.move_plan` (arm_io.MovePlan) replaces streaming; `trajectory` is still
  built (servo-equivalent nominal path), validated and stored, never sent. Test = staircase moves
  (initial hold STAIR_HOLD_S, then per step a movel to the level and back home, each followed by
  STAIR_HOLD_S timed from the return). Reference and drift: empty plans, no motion command. The
  approach home before the run is a movel at 5 mm/s (`_go_home_move`). `stair_rotation` and a
  non-"still" reference are refused in this mode (how movel times a rotation about the phantom
  point is unverified; a moving reference would mix modes). Motion id `<regime>-movepose-r<n>`.
- **armctl calls.** `arm.move_pose(Pose.from_vec(tcp), MotionParams(velocity=STAIR_SPEED_M_S,
  acceleration=EXCURSION_ACCEL_M_S2, blend_radius=0.0), settle=True)`; abort: `arm.stop()` from
  another thread (move_pose raises MotionError "interrupted"), retried every 50 ms while a move is
  in flight (`MOVE_STOP_REPEATS`) because a stop written before the robot picks up the command can
  be lost (AC driver.py:968-975).
- **Threads.** `MoveSequenceWorker`: mover thread (validate_move from the measured pose,
  fence.check_target, move_pose, hold) and monitor thread (stale > POSE_STALE_S, dead logger,
  fence.check_measured, tracking error against the commanded segment). Exceptions land in `box`;
  the session's `poll()` raises them from the array pump. Ctrl-C / any abort: `request_stop()` in
  the session's `finally`, after `hv_off`; `open_arm` exit stops again.
- **Array timing.** The test phase's pulse count = `plan_duration_bound` x PRF: per move armctl's own
  timeout at slider 100 % (`max(1.5 t_trap + 1, 3)` s, past which move_pose stops the arm and
  raises) + armctl's settle timeout (2 s) + `MOVE_OVERHEAD_S` (0.5 s), plus every hold. stair_axial,
  100 moves: 752 s (75 200 pulses at 100 Hz, 7 520 at 10 Hz) against 237 s nominal servo path. The
  array program always runs its full count; when it ends, `moves/` attrs record
  `arm_finished_before_array_end` (False is also warned) and the session waits for the arm
  (remaining bound + 10 s).
- **Run file.** `phases/<name>/moves/` (runfile docstring): targets, measured start pose, t_issue,
  t_return, hold_t0/hold_t1 on the perf_counter clock of arm_log and live; attr `move_mode` on every
  phase. `arm_log/commanded_tcp` is NaN throughout (no setpoints); `tracking_report` then returns
  `{"n": 0}`.
- **Live results as they arrive** (all live test phases, both modes): the sources hand new
  results to `RunWriter.live_sink` every `LIVE_FLUSH_S` (1 s) and once more after an abort;
  `live/` attrs `complete` (False until the segment returned), `n_flushed`, `host_t_before/after`.
  Main-thread cost: one append + H5Fflush per second, ~0.5 ms median (max 39 ms, first write) for
  100 rows x 238 channels on the internal SSD; the T7 is unmeasured.
- **Not verifiable without hardware:** movel timing and settle on the CB3 (armctl's 1e-3 rad/s
  settle may time out every move: +2 s and a warning each), stop latency and the 3 m/s^2 stopl,
  the stop-before-pickup race, the monitor's false-positive rate under the 100 Hz pump, controller
  behaviour of movel for a combined rotation, the T7's flush time.


## 19. Continuous sweep through home and the still settle wait (exp1; added 2026-11-15)

Bench finding (2026-11-14): after every move the arm makes small joint hops (0.1-0.25 mm at the
tool) for up to ~2.5 s, so the 2 s staircase holds are not stable levels, and a still set
recorded right after a move can contain them.

- **Sweep (`STAIR_MODE = "sweep"`, `EXP1_STAIR_MODE`).** A third staircase mode, translation
  regimes only (`stair_axial`, `stair_lateral_x`, `stair_lateral_y`). The test phase is
  `exp1_motion_regimes.sweep_trajectory`: home -> -`SWEEP_EXTENT_M` (lead-in), `SWEEP_CYCLES` x
  (-extent -> +extent -> -extent), -extent -> home, each piece one `geometry.move_linear` at
  `SWEEP_SPEED_M_S` with `EXCURSION_ACCEL_M_S2` (= `MOVE_ACCEL_M_S2`) raised-cosine ramps and no
  hold, plus one repeated home sample at each end (validate_trajectory needs rest at both ends).
  Home is crossed at cruise speed 2 x cycles times. Defaults 3 mm, 5 mm/s, 10 cycles: 26.96 s.
  `stair_rotation` (added later the same day): the same legs as `geometry.rotate` pivots about
  `ROT_AXIS_A` (A z) through the phantom point, +-`SWEEP_EXTENT_RAD` (2 deg) at
  `SWEEP_ROT_SPEED_RAD_S` (2 deg/s) with `ROT_ACCEL_RAD_S2` ramps: 45.54 s; p stays at home, the
  envelope's rotation / angular speed / TCP-excursion checks see the full +-extent. Refused:
  `STAIR_MOVE_MODE = "move_pose"` (a sweep is one streamed path), `STAIR_REF_MOTION = "staircase"`
  (not built). Reference and
  drift are unchanged (still sets). Raw: checked against one board segment like a raw staircase
  (the 27 s default fits at 50 and 10 Hz). On the axial regime the sweep goes `extent` toward the
  array, which the from_home staircase (all +z) never does; `validate_trajectory` and the
  runtime fence see the whole path, so a clearance that leaves less than `extent` refuses the run
  before any device is touched.
- **Run file of a sweep.** Motion id `<regime>-sweep-r<n>-<hash>` (file name
  `exp1_stair-axial-sweep-r1-..._live_100hz_HHMMSS.h5`). `params.exp1`: `sweep` (bool),
  `sweep_dof`, `sweep_extent_m`, `sweep_speed_m_s`, `sweep_cycles`, `sweep_accel_m_s2`, `sweep_axis`;
  a rotation sweep has `sweep_extent_rad`, `sweep_speed_rad_s`, `sweep_accel_rad_s2` instead of the
  `_m` keys, and in trajectory_meta `dof` "rotation", `extent_rad`, `speed_rad_s`, `accel_rad_s2`,
  `center_m`, segments `from_rad` / `to_rad` (signed angle about `axis`); crossings are angle = 0.
  `phases/test` trajectory_meta: kind `sweep`, `axis`, `extent_m`, `speed_m_s`, `accel_m_s2`,
  `cycles`, `duration_s`, `home_crossings_s`, and `segments`, one per piece: `label` ("lead_in",
  "c<NN>_plus" / "c<NN>_minus" = cycle NN moving toward +extent / -extent, "return_home"), `kind`
  ("lead_in" | "pass" | "return_home"), `cycle`, `direction` (+1 / -1 along `axis`), `from_m`,
  `to_m`, inclusive sample indices `i0` / `i1` into `trajectory/`, `t0_s` / `t1_s` from the first
  sample. Host time of trajectory sample i = `stream_result.t_first` + i / rate_hz (the first
  setpoint); `arm_log` (p_m, commanded_tcp) gives logged and commanded displacement on the same
  clock as `live/host_t`. A pass splits at its home crossing into inbound (toward home) and outbound.
- **Settle wait (`STILL_SETTLE_S`, `EXP1_STILL_SETTLE_S`, 5 s).** `PhaseSpec.settle_s`: in
  `session.run`, after the phase's prompts and before `begin_phase`, HV on and the arm worker,
  `_settle_still` sleeps `settle_s` with no motion command (the previous stream or move has ended
  and the arm holds at home) while the pose logger keeps logging; the bracket is stored as the
  phase attr `settle`. exp1 sets it on the still reference (`STAIR_REF_MOTION = "still"`) and the
  drift phase of every staircase mode (from_home, cumulative, sweep; servo and move_pose); other
  phases and experiments keep 0. The wait is a full `settle_s` from the moment it starts, whatever
  came before (the approach home, the test phase's return, or nothing); time spent at the
  operator's "go" prompt only adds to it. It adds wall time, not pulses.


## 20. Experiment 2: breathing motion "resp" (added 2026-11-15 in exp1, moved to its own experiment the same day)

Experiment 2 is now `exp2_respiration.py` (EXPERIMENT "exp2", files `exp2_resp-r<n>-<hash>_<mode>_<rate>hz_<time>.h5` in `<SAVE_ROOT>/exp2/<day>/`, `params.exp2`, settings `EXP2_RESP_*`, `EXP2_RAW_NO_SPECKLE`, `EXP2_REF_STILL_S`, `EXP2_DRIFT_STILL_S`, `EXP2_STILL_SETTLE_S`, `EXP2_ARMONLY_TAIL_S`); exp1 no longer has a `resp` regime. The former experiment 2 (closed loop, never run on hardware) is kept as `legacy_closed_loop.py` / `legacy_closed_loop_analysis.py` (EXPERIMENT and params key "legacy_loop", master folder `legacy_loop`, settings `LEGACY_LOOP_*`); `analyze(2)` refuses, `analyze_legacy_closed_loop(...)` runs the old analysis.

`exp2_respiration.resp_trajectory`. Per array axis i, d_i(phi) = s_i r_i [cos(lag_i) - cos(phi - lag_i)],
r_i = `RESP_EXTENT_M`[i] / 2, s_i = `RESP_SIGN`[i] (+-1), lag_i = `RESP_LAG_RAD`[i] (y is the reference,
lag 0; the default 30 deg on z is a PLACEHOLDER). Each axis spans exactly its p-p extent, d(0) = 0 (home =
end-exhale), phi = pi is end-inhale, and a lagged axis passes home on the far side by r_i (1 - cos lag_i)
(z: 0.33 mm away from the array at the defaults; the toward-array reach is 4.665 mm, not 5). Same-frequency
sinusoids, so the path is a planar ellipse p = A (1 - cos phi) + B sin phi with A_i = s_i r_i cos lag_i,
B_i = -s_i r_i sin lag_i. `geometry.tilted_ellipse` cannot express it (it orthogonalises the sin term
against the cos term), so `geometry.ellipse_loop` (beside it) takes A and B with the same timing: dwell
`RESP_DWELL_FRAC x RESP_PERIOD_S` at home, then per breath phi = pi (1 - cos(pi s)) (rest at both ends),
then the dwell; `RESP_CYCLES` breaths. Defaults (4, 15, 5) mm, (+1, +1, -1), (0, 0, 30 deg), 4 s, 0.4, 5:
21.6 s, peak speed 29.5 mm/s, peak acceleration 0.136 m/s^2 (finite differences at 125 Hz, the quantities
`validate_trajectory` checks), loop width 2.41 mm. Phases (`build_phases`) as an exp1 staircase with a still reference:
`REF_STILL_S` still reference with the `STILL_SETTLE_S` settle, test, and in live mode the drift phase; `params.exp2.ref_motion`
= "still". Raw: one board segment like every raw phase (`check_plan`).

Breath-to-breath variation (`RESP_AMP_SCALE_RANGE`, `RESP_PERIOD_SCALE_RANGE`, default (1, 1); `RESP_VAR_SEED`, default 1): breath k is the nominal breath with every displacement times a_k and its whole period (motion and dwell) times q_k, both uniform draws from one `default_rng(seed)`, all amplitudes first, then all periods (`resp_breath_scales`); the lead-in dwell stays nominal, (1, 1) gives the unvaried samples exactly, peaks / ranges / duration and the raw sizing are of the realised path, and `trajectory_meta.breaths` / `params.exp2.resp_breaths` hold the per-breath table (scales, period, start, end-inhale, dwell start, end, sample indices).

Run file: motion id `resp-r<n>-<hash>`. `phases/test` trajectory_meta kind `resp`: `extent_m`, `sign`,
`lag_rad`, `period_s`, `dwell_frac`, `cycles`, `A_m`, `B_m`, `center_m` (= A), `semi_major_m` /
`semi_minor_m` (semi-axis vectors from the SVD of [-A B]), `plane_normal` ((-A) x B normalised; None when
the loop is a line), `loop_width_m` (2 |semi_minor|: the largest inhale/exhale separation normal to the
major axis), `range_min_m` / `range_max_m` (sampled per-axis extremes), `end_inhale_m`, `end_inhale_s`,
`peak_speed_m_s`, `peak_accel_m_s2`, `move_s`, `dwell_s`, `cycle_s`, `duration_s`, and `segments`:
"lead_in" (first dwell), "c<NN>_inhale" (phi 0 -> pi), "c<NN>_exhale", "c<NN>_dwell", each with `kind`,
`cycle`, inclusive `i0` / `i1`, `t0_s` / `t1_s`; a dwell's t0_s / t1_s are where the dwell at home starts
and ends. `params.exp2` repeats these as `resp_*` (and `resp` = True).

Raw rate. Nothing in this layer limits raw mode to 50 / 10 Hz: `config.RAW_PRFS_HZ` is the protocol list
(`RAW_FAST_HZ`, "lower it if the hardware cannot keep up"), and the scripts only print a note for another
rate. The checks that do bound a rate are the iteration timing (`array_io.iteration_layout`: 2.2 ms with
the speckle events, 0.22 ms without) and the board fill per segment (`array_io.board_max_iterations`).
Interrogation only, one segment holds 40 097 iterations (401 s at 100 Hz); with the 10 speckle events,
4 009 (40 s at 100 Hz). Whether the bench sustains raw 100 Hz was not checked here. `EXP2_RAW_NO_SPECKLE` (master, default
False; module `RAW_NO_SPECKLE`) makes the master pass `--no-speckle` to exp2 raw entries and the script
treat it as given.

Arm-only mode (`--mode armonly`, master `exp2("armonly")`, for filming with an external imager): one phase
"test" in `config.MODE_ARM_ONLY` ("armonly", not in `config.MODES`): `STILL_SETTLE_S` still at home (phase
settle), the breaths, then `ARMONLY_TAIL_S` streamed hold at home (`trajectory_meta.armonly_tail_s`,
`breaths_duration_s`). `session.run` uses `session.NullSource` (connects to nothing; `prepare` /
`run_segment` raise) and refuses the run if the real array or the supply is requested; the plan has
n_seg = 0, so no array program exists and no HV prompt is asked; the master never emits `--array` or
`--power-supply` for an entry with `array=False`, and the script refuses those flags. The file has the arm
log, the trajectory and its metadata, calibration and settings; `wfs/` and `segments/` are empty groups,
no `live/`, `array_info` = {"arm_only": true, "note": ...}, `devices.array` = "none (arm only)", `timing` =
{"arm_only": true}, phase attr `mode` = "armonly", `params.exp2.prf_hz` = null. Named
`exp2_resp-r<n>-<hash>_armonly_<time>.h5`; the motion id includes the tail, so it never pairs with a live or
raw run.

## 21. Experiment 3: cone pivot about the fiducial (added 2026-11-15)

`exp3_cone_pivot.py` (EXPERIMENT "exp3", motion id `cone-r<n>-<hash>`, files
`exp3_cone-r<n>-<hash>_<mode>_<rate>hz_<time>.h5` / `..._armonly_<time>.h5` in `<SAVE_ROOT>/exp3/<day>/`,
`params.exp3`), structured as `exp2_respiration.py`: modes live / raw / armonly, `EXP3_RAW_NO_SPECKLE`,
`EXP3_REF_STILL_S`, `EXP3_DRIFT_STILL_S`, `EXP3_STILL_SETTLE_S`, `EXP3_ARMONLY_TAIL_S`; same phases.

Trajectory `geometry.cone_pivot(axis, half_angle, period, revs, ramp, direction)`. Frame
(`geometry.cone_frame`): a = unit cone axis (`CONE_AXIS_A`, any non-zero A-frame vector, normalised; the
registry asks for |a| = 1 within 1e-6; default A y), e1 = A z orthogonalised against a (A x if a is
along A z), e2 = a x e1. Lean direction l(phi) = cos(phi) e1 + sin(phi) e2, tilt axis u = a x l,
R = rotation by theta about u through the phantom point (p = 0), so R a = cos(theta) a + sin(theta) l:
pure swing, rotvec . a = 0 (no twist). For the default a = A y: phi = 0 leans toward A z (away from the
array), phi = +90 deg toward A x. phi = direction 2 pi i / n_rev from the first motion sample (constant
rate throughout); theta = half_angle (s - sin(2 pi s) / (2 pi)) on the ramp out, the half-angle for revs
revolutions, the mirror on the ramp in, so theta' and theta'' vanish at the ramp ends (angular velocity
and acceleration continuous). One repeated home sample at each end. Segments `ramp_out`, `rev_01` ..
`rev_NN`, `ramp_in` (i0 / i1 inclusive, t0_s / t1_s). Per-sample commanded tilt and azimuth:
`geometry.cone_angles(trajectory_meta, n)` (exact, phi unwrapped), or tilt = |rotvec|, lean = rotvec x a.
`trajectory_meta` also carries e1, e2, azimuth_rate_rad_s, n_ramp, n_rev, i_motion0 / i_motion1 and the
finite-difference peaks `peak_ang_speed_rad_s`, `peak_ang_accel_rad_s2`; `params.exp3` repeats them as
`cone_*`.

Defaults (1 deg, A y, 20 s, 3 revs, 5 s ramp): 70.016 s, peak angular speed 0.0076 rad/s (0.43 deg/s),
peak angular acceleration (second difference of rotvec, as validated) 0.0064 rad/s^2. Bench calibration
(`calibration_15Nov26_phantom_33mms.json`, offset (-88.9, 0, -140.7) mm, phantom 175 x 190 x 60 mm,
clearance 50 mm): TCP excursion 2.90 mm (limit 30 mm), nearest-corner approach toward the array 1.65 mm
(limit 25 mm = min(max |z| 25 mm, clearance - 5 mm)), so about 48.3 mm of the 50 mm gap remains. The
validation's angular-acceleration metric (second difference of rotvec) includes the rotvec's rotation
about the cone axis, theta phi'^2: a short period at a large half-angle raises it quickly.

The former experiment 3 (`exp3_pivot_about_focus.py` / `exp3_analysis.py`, never run on the phantom) is
`legacy_pivot.py` / `legacy_pivot_analysis.py`: EXPERIMENT, params key and master folder "legacy_pivot",
output files `legacy_pivot_summary.json` etc., settings `LEGACY_PIVOT_*`, master `legacy_pivot(...)` and
`analyze_legacy_pivot(...)`; `analyze(3)` refuses.
