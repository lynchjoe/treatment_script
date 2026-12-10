# VPETS_motion

Histotripsy of a gel phantom that a UR5 moves through a breathing path, with the liver array
deciding every 10 ms, from its own echoes (VPETS), whether and where to fire. Successor of
`VPETS_motion_comp/` (2026-12-06, a completed record: read it, never edit it).

## Mental model

One treatment is one run of one script, in one connection to the array and the arm:

1. **Capture.** The arm breathes a few breaths. Every 10 ms the array fires the interrogation
   pulse (8 interleaved element groups, 0.4 us) and keeps the echo in board memory.
2. **Choose.** The host fetches those echoes and picks K references: the rest medoid, then one
   medoid per breathing-phase bin. Each reference has a threshold and a target (where the
   phantom is at that phase). A figure and a table are shown; the operator types `go`.
3. **Load.** One more pulse whose callback tells every board "copy captured pulse i into
   reference slot k" (the echoes are still in board RAM; nothing is re-captured).
4. **Treat.** Every 10 ms frame: interrogation -> each board returns its K distances -> the host
   decides (`funcs/vpets.py`: `ratio`, `nearest`, `argmin`, then the arm rule `none` / `gated`
   / `comp`) -> the resume carries FIRE and the steering partition -> the board fires the next
   cube location at that partition, or idles. The location advances every frame either way, so
   the per-location dose count is exact, with one exception: a late resume (a fault, which stops
   the run and marks the frames around it suspect) can deliver one pulse the log does not count.

COLD and HOT are the only two modes:

| | COLD | HOT |
|---|---|---|
| supply | never connected; `enablePowerSupplyOutput` is replaced by a function that raises | connected at setup (typed `SUPPLY`), output forced off, then V and A |
| boards told V | yes: `setPowerSupplyVoltage` with no supply connected only sends the boards the voltage (needed to build `fireAt(pressure=)`), typed `COLD` | yes, by the same call |
| output on | never | typed `ENABLE` before the capture, and again before the treatment (after the charge times are printed); off after each |
| transmits | nothing (provided the front-panel output is off: typed in the `COLD` prompt) | yes |

Everything else (arm motion, capture, references, load, the command tree, stamps, dose
bookkeeping, files) is identical in both, so a COLD run is the rehearsal of the HOT one. One
difference follows from physics: a COLD capture holds noise, not echoes. When no references can be
chosen from it, a COLD run loads `vpets.cold_references` (K pulses spread over the capture, loose
thresholds) so the frame loop, the decisions and the partition switches still run.

## Files

| File | What |
|---|---|
| `run_motion.py` | The file you edit and run: every parameter at the top, the steps to uncomment under `__main__`. |
| `funcs/session.py` | `setup()` -> `Session`: arm, array, supply guard, typed words, the host callback class, `close()` on every exit path. |
| `funcs/vpets.py` | Decision rules (top of file), the interrogation pulse, reference choice, targets, the reference figure. |
| `funcs/treat.py` | `run()`: capture, choose, load, treat. The command trees are written out in the functions that build them. Per-frame controller, dose, charge-time check. |
| `funcs/arm.py` | Calibration, envelope and fence, the breathing path, streaming, stop, one-way shift, return home, arm-only runs. |
| `funcs/steering.py` | The treatment cube and its partitions. |
| `funcs/runfile.py` | The HDF5 run file (layout below) and exclusive file creation. |
| `bench/oneshot_check.py` | COLD: do the boards clear FIRE after the treatment pulse? Writes the record a HOT treatment requires. |
| `bench/partition_rehearsal.py` | COLD: the treatment command tree firing every frame while the host steps partitions; each board's steering readback says which row it fired. |
| `funcs/imaging.py`, `funcs/targets.py`, `funcs/lesions.py`, `tools/` | GE capture over ssh, pigMotion targets, lesion scans (the imaging side). Its ssh settings (capture host, remote checkout, remote Python) are set from `IMAGER` in `run_motion.py`, not edited in `imaging.py`. |

## A day

1. Arm only: `arm.calibrate(...)` at the first site (guided axis check), then for each further
   site `arm.shift_phantom(...)`, which moves the phantom and writes that site's calibration.
   Motion imaging (`arm.image_breath`, one GE clip per probe angle) and the lesion sweeps
   (`arm.lesion_sweep`, with a calibration whose envelope allows the sweep) are arm-only runs:
   the clip is started over ssh, timed so that it holds the motion and not the approach or return,
   and the expected clip window is printed against the arm's motion afterwards.
2. `setup()` in COLD. `bench/oneshot_check.py` and, once, `bench/partition_rehearsal.py`.
3. COLD: `treat.run(s, plan, reference_only=True)` to see the references; then a full COLD
   `treat.run(s, plan)` to rehearse.
4. HOT (ask Joseph, every run): `treat.run(s, plan)`.
5. If anything aborted with the arm away from home: `arm.return_home(s.arm)`.

Known array stall: if `connectToFpgas` has not returned after 45 s a line says so; Ctrl-C and
relaunch.

## Run-file layout (`funcs/runfile.py`)

One HDF5 file per run, created exclusively (`h5py.File(path, "x")`). Times are host
`perf_counter` seconds unless named `_utc`; lengths in metres unless named `_mm`.

```
/  attrs
   schema         "VPETS_motion/run/1"
   kind           "treat" | "refs" (reference-only) | "arm" (arm-only run)
   created_utc    ISO 8601, at creation
   closed_utc     ISO 8601, written by close() only (absent: the process died before close)
   closed_perf_counter  host perf_counter at the same moment: the exact anchor between the arm
                  log's host_t and UTC (the arm log may end before closed_utc on an abort, where
                  the arm is disconnected before the file is written)
   aborted        True from creation until a clean close
   abort_reason   "" after a clean close; NOT_CLOSED_REASON until then; else why
   params         JSON {"treat": {...}} for treat/refs runs, {"arm": {...}} for arm-only runs
                  (site, arm, decision_rule, mode COLD/HOT, pressure, dose, K, thresholds,
                  steering, frame budget, charge-time check, breath path, ...)
   summary        JSON, written at close: dose, fires, frames, faults, stop reason, times
   git            JSON, treatment_script / sukesChip / armctl commit and dirty flag
/calibration      attrs json = calibration.json text as used
/channels/        element (n_ch,) devIdx, xyz_m (n_ch, 3), board (n_ch,)   (treat/refs runs)
/phases/<name>/   attrs: role, trajectory_meta (JSON; kind "resp" for breath paths),
                  settle (JSON {"settle_s", "t0", "t1"} or {}), stream_result (JSON: n_sent,
                  reason, t_first = host time of the first setpoint = path time 0)
    trajectory/   p_m (n, 3), rotvec (n, 3), mark (n,), tcp (n, 6); attrs rate_hz
                  (the commanded path)
  capture/ only:
    wfs/interrogation   (n_pls, n_ch, n_sample) int16, the captured echoes in board order
    board_t             (n_pls, n_ch) board CLOCK_MONOTONIC s per record
    t_s                 (n_pls,) pulse time from the first pulse, median over channels
    references/         index (K,) captured pulse loaded into slot k; wf (K, n_ch, n_sample);
                        threshold (K,) counts^2; phase (K,) (NaN = rest); bin_centre (K,);
                        target_A_m (K, 3); n_members (K,); energy (K,) counts^2;
                        d_rest (n_pls,); in_motion (n_pls,); pulse_phase (n_pls,);
                        attrs: k_thr, k_thr_motion, rest_split, targets source
  treat/ only:
    frames/       one row per 10 ms frame, appended every second while it runs:
                  attr n_rows = rows committed (every column; a partial block is cut back);
                  host_t, decide_t, pls_n, frame, pass_idx, loc, dist (n, K), valid,
                  nearest, selected, want, fire, slot, partition, flag, flag_value, count,
                  board_vals (n, n_boards, 10) float32, suspect, fault,
                  stamp_idx_min, stamp_idx_max, stamp_count_min, stamp_count_max, stamp_present
                  attrs complete, controller_errors (JSON)
/arm_log/         one row per RTDE packet over the whole run (125 Hz):
                  host_t (n,), ctrl_t (n,), seq (n,), actual_tcp (n, 6),
                  commanded_tcp (n, 6) (NaN = no servo setpoint in effect), qd (n, 6),
                  p_m (n, 3) phantom point in the array frame (0 at home), rotvec (n, 3);
                  attrs packet_report (JSON), written_perf_counter / written_utc (a second anchor)
```

The same keys as `VPETS_motion_comp` where both have them (`params` JSON, `arm_log/host_t`,
`actual_tcp`, `commanded_tcp`, `p_m`, `phases/<name>/frames/<key>`, `trajectory_meta`,
`settle`, `created_utc`, `closed_utc`, `aborted`), so a reader written against one reads the
other. Differences: no `mref_reference/` (here `references/`), no `offset_mm` frame column, no
steer readback, and `params` has one top-level entry (`treat` or `arm`).

Arm-only runs (`kind` "arm"): `params` = `{"arm": {site, angle_deg, ...}}` (one `angle_deg`);
phases `breath` (trajectory_meta kind "resp": move_s, cycles, breath_variation False, segments in
path time, lead_hold_s) or `approach` / `sweep` / `return` (sweep: kind "lesion_scan" with axis,
axis_unit, half_range_m, speed_m_s, lead_s, tail_s, pre_hold_s = the still before the sweep in path
time); root attr `clip` = the capture's result line plus `local_folder`; root attr
`clock_offset_files` = the clock-offset files measured before the clip and after its fetch. `stream_result.t_first` of
a phase is the host time of its path's first sample.

Treatment time = `host_t` of the last fired frame minus `host_t` of the first frame.
