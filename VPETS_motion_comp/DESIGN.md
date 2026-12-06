# VPETS motion compensation in vitro: design

**Status: design agreed except where marked open. Nothing here is built or run.** Decisions are
**D<n>** in section 5. Values marked PLACEHOLDER are not chosen.

## 1. Question

A UR5 moves a gel phantom through a breathing-like path in front of the stationary liver array
(the bench of `vpets_in_vitro_2026`, exp2). The target is a 1 cm cube in the phantom. Three
treatments, one per phantom site, report treatment time and lesion morphology:

| Arm | Fires when | Steers to |
|---|---|---|
| `none` | every frame | the home cube |
| `gated` | the nearest reference is the home (end-exhale) reference and under its threshold | the home cube |
| `comp` | the nearest reference is under its threshold (D11) | that reference's cube |

In `gated` and `comp`, if the nearest reference is not under its threshold the pulse is withheld;
`none` ignores the classification. Expected: `gated` gives the best lesion and the longest time, `none`
the worst lesion and the shortest time, `comp` close to `gated` in shape and to `none` in time.

## 2. Frames and units

- **Array frame (A):** as `vpets_in_vitro_2026`: +x lateral, +y bench vertical (down), +z acoustic
  axis away from the array, origin at the geometric focus. Steering locations are in A.
- **pigMotion world (W):** depth (image down) = +z; image-right of the video at angle θ is
  (cos θ, sin θ, 0). The probe's rotation axis is W's z axis.
- **Registration:** a rigid transform T_AW (W → A) fitted from cavitation clouds (§4 S1).
- Lengths in the code are metres unless a name says `_mm`, as in `vpets_in_vitro_2026`.

## 3. Components

```
GE scanner --ethernet/AppAPI--> S2 clips (mp4 per angle) --> pigMotion (manual clicks) --> trajectory in W
                                                                                     |
                                     S1 cavitation clouds --> T_AW -------------------+--> targets in A
                                                                                                |
UR5 breathing path --> S3 reference run (raw interrogation + arm log) --> S4 K references + thresholds
                                                                                                |
                         S5 upload: K reference slots + steering (partitions | offsets) <-------+
                                                                                                |
                         S6 treatment run: per frame interrogation -> boards' K distances ->
                            host decision -> RESUME (fire flag + partition | offset) -> treat
                                                                                                |
                         S7 readout: B-mode volume and/or sectioning -> lesion mask -> Dice, time
```

## 4. Stages

**S0 Session calibration.** `vpets_in_vitro_2026/session_calibration.py` as is: home pose, array axes,
envelope, clearance.

**S1 Registration (imager W → array A).** With the phantom at home, fire short cavitation clouds at
A = (0,0,0) and six offsets (±5 mm in each of x, y and z; PLACEHOLDER). Image each at the pigMotion
probe angles; locate each cloud in W the same way the target is located (pigMotion clicks on frame 0).
Fit T_AW by least squares (Kabsch); report the residual per cloud. The points fix rotation, which a
single cloud cannot, and the ±z pair takes them out of one plane, so a mirrored W (wrong +x label or
flip_y) shows as residual instead of fitting exactly. The clouds also mark the phantom; they are placed outside the treatment sites.

**S2 Motion imaging.** For each probe angle θ (set by hand on the holder's tick marks), the arm runs
the breathing path in arm-only mode (as exp2 `armonly`: no array, no supply) while the GE records a
clip. Each clip is written as `<θ:03d>_<tag>.mp4` so pigMotion reads the angle from the name, with a
sidecar JSON holding the GE geometry (mm per pixel), timestamps and the arm-run file it belongs to.
pigMotion then gives the target trajectory in W over one breath; T_AW maps it to A.

**S3 Reference run.** The arm runs the breathing path (`REF_BREATHS` breaths, less per-breath
variation than exp2; PLACEHOLDER); the array records the interrogation pulse only (raw, as exp2
`--no-speckle`), with the arm log. Supply on (the interrogation pulse needs it).

**S4 References (offline).** K references by D1: the at-rest medoid plus K-1 time-binned medoids of
the in-motion pulses, each with a noise-floor threshold. Each maps to a target in A through the
pigMotion trajectory (D8). The home reference is the at-rest one.

**S5 Upload.** Reference waveforms to slots 0..K-1 (`feedback.loadReferenceWaveform(slot=k, count=K)`).
Steering, two variants built side by side and chosen on the bench:
- **(a) partitions:** K partitions of `N_LOCS` locations each; partition k = the cube's location
  list shifted to target k. Location i is the same phantom point in every partition, so per-location
  dose counts survive a switch. Needs the sukesChip partition path finished (§8).
- **(b) offsets:** one cube at the home target; the resume carries the absolute offset target k −
  home (`feedback.offsetSteering`, fires built with `fireAt(live_offset=True)`). Works today.

**S6 Treatment run.** One frame = interrogation pulse, then the treatment pulse(s), as
`sukesChip/histotripsy/demos/games/plate_racquetball.py` orders its ping before the ball: the
interrogation's resume carries the decision, and the treatment pulse armed after it applies it in the
same frame on every board.
- Boards: multi-reference L2 against slots 0..K-1, returned per board per reference.
- Host `onData`: combine the boards' values into K distances; take the argmin; if it is under its
  threshold (and, for `gated`, is the home reference) set the fire flag and the partition/offset,
  else clear the fire flag. Write all of it on the resume (`setUserFlagOnResume`,
  `steerToPartition` or `offsetSteering`). Nothing in `onData` may wait on the array.
- Treatment pulse in a `beginIf(condUserFlagIsSet(FIRE_FLAG))`, stepping through the cube's
  locations; the host counts fires per location.
- The run ends when every location has `PULSES_PER_LOC` fires (**D7**); treatment time is from the
  first frame to that point. Every frame's distances, decision, partition/offset and arm pose are
  logged.

**S7 Readout.** Lesion mask from a post-treatment B-mode volume (the same hand-rotated angles,
reconstructed) and/or from sectioning the phantom (**D6**); Dice against the reference shape; time
from S6.

## 5. Decisions

**D1 References (decided).** From the reference run:
1. The at-rest reference is the medoid of the whole recording (with a dwell at end-exhale, the most
   occupied state, as in the VPETS paper), then re-taken as the medoid of the dwell set (D9), which
   that first medoid can miss by a fraction of a millimetre. Its threshold: D9.
2. Pulses above that threshold are "in motion".
3. The in-motion pulses are split into K-1 equal time bins, and each bin's medoid is a reference,
   with its threshold by the same rule over its bin. K (default 8, total including rest, at most 10: each board returns 10 values per pulse)
   is a setting, so runs with other K can be compared.
4. Each reference's target is the pigMotion trajectory at the phase of that reference's own medoid
   pulse, not the bin centre (D8), so the target matches the waveform.

**D8 (decided) Time bins and the pigMotion mapping.** In-motion pulses are grouped into excursions
(a run of in-motion pulses between leaving rest and returning; short gaps debounced). Each pulse gets
its normalised excursion phase in [0, 1]; the K-1 bins are equal in that phase, pooled over all
breaths. pigMotion's clip runs from first inhalation to last exhalation, so the same phase indexes its
trajectory and gives each reference's target. Adjustable at the bench.

**D9 (decided) The at-rest threshold.** The whole recording's distances to the rest medoid are split
into a low and a high cluster (two-cluster split); the low cluster is the dwell set and the threshold
is mean + k_thr std over it. The still set at home before the breaths (as exp2 `REF_STILL_S`) is also
recorded, and its noise-floor threshold logged for comparison only.

**D9 additions (decided).** The two-cluster split is on log10 of the distances (the dwell cluster is
tight while motion distances span decades; a linear split admitted pulses 0.56 mm off rest). A dwell
set under 20 % of the recording is refused (no dwell). Phase 0 is where the distance first crosses the
rest threshold, as it would be in vivo; its lag behind the arm's true onset is measured from the arm
log in the analysis, not corrected. The references file is written next to its run under save_data/.

**D11 (decided) Decision rule.** Fire only if the single nearest reference is under its own threshold
("argmin"). The alternative ("table": the nearest among those under threshold) fired at a motion
partition on about 11 % of rest frames in a synthetic test. The board-side fire flag is one-shot:
a sukesChip client change (partitions branch) clears it on the board right after each treatment
pulse, so a replayed or fallback resume cannot fire an uncounted pulse at the previous frame's
steering. Until that is deployed the run stops on any result gap.

**D12 (decided) sukesChip partitions.** An out-of-range partition index is refused on the host; if one
ever reaches the boards, every board stops with a named error. Partitions are cleared on connect, so
board state from an earlier host session cannot steer a later program. Partitions must be set before
building the commands that steer from them (the build-time timing bounds cover all K).

**D2 (decided).** Every arm runs the interrogation pulse and logs the VPETS distances and decision;
`none` ignores them.

**D3 (decided).** Treatment parameters are PLACEHOLDER constants at the top of the script that fires,
in two sets: `cavitate` (treatment) and `no_cavitate` (the same sequence below cavitation threshold,
for hardware tests). One switch selects the set; the run file records which.

**D4 (decided).** `vpets_in_vitro_2026/common/` is copied as a snapshot into `VPETS_motion_comp/common/`.

**D5 (decided).** One phantom, one site per arm, a fiducial at each site (what pigMotion clicks). The
arm shifts the phantom so each site sits at the focus (one home pose per site); each site gets its own
motion imaging (S2) and reference run (S3). The probe holder is fixed, its axis along the array z axis,
so registration (S1) is done once per session.

**D10 (decided) Breathing path.** Start from exp2: extents 4 / 13 / 5 mm (x / y / z; y cut from exp2's 15 so the peak speed with 1.1 scales stays near 30 mm/s), 4 s period, 40 %
dwell, per-breath amplitude and period scales drawn from 0.9-1.1. PLACEHOLDERS. S2 motion imaging runs
with NO per-breath variation (scales fixed at 1): pigMotion aligns the clips of every angle at their
start frames and assumes the same breath in each. S3 and S6 keep the variation.

**D6 (decided).** Readout by B-mode volume and by sectioning. Dice against the prescribed cube (the
theoretical ideal) and against the `gated` lesion (the realistic ideal).

**D7 (decided).** Fixed dose per location; treatment time varies by arm.

## 6. Hardware checkouts (each runnable on its own)

| Check | Needs | Shows |
|---|---|---|
| `hw_ge.py` | GE on ethernet only | connect (incl. the macOS TLS question, §8), frame rate, geometry, a recorded clip pigMotion opens |
| `hw_registration.py` | array + supply, phantom, GE | clouds at the five points, T_AW and its residual |
| `hw_partitions.py` | array, supply OFF | partitions upload, switch on resume, read back on every board |
| `hw_refs.py` | array, supply OFF | K slots load; multi-reference op returns K values per board (on noise) |
| `hw_loop.py` | array + supply (low), arm | arm parked at known poses; the host picks the right reference; fire flag and steering follow; frame rate with the host in the loop |

## 7. Files (planned)

```
VPETS_motion_comp/
  DESIGN.md            this file
  run_motion_comp.py   settings + every action as a commented line (as run_vpets.py)
  ge_capture.py        S2 clips and S1 cloud images from the GE
  registration.py      S1 fit
  references.py        S4
  steering.py          S5 cube, partitions, offsets
  treat.py             S6, one arm per invocation
  readout.py           S7
  hw_*.py              §6
  common/              D4
  tests/               hardware-free tests (synthetic array, fake arm, sim scanner)
```

## 8. Known risks

- **GE on macOS.** PyAppAPI's macOS HostLoader has no TLS network loader: an authenticated connect
  is refused (`SecureStreamingUnsupported`), and only `auth=False` reaches the scanner. Whether the
  scanner accepts an unauthenticated stream is unknown until `hw_ge.py` runs. Fallbacks: a Linux
  machine for capture, or DICOM export from the scanner.
- **Steering partitions** are unfinished in sukesChip (`PhaseLocDataOpMsgs.setSteeringPartition`
  `# TODO: Update`, `mem_idx0` not implemented client-side). Variant (b) does not depend on them.
- **Multi-reference board ops** have not been used by the in vitro scripts (one slot only); the
  per-reference return layout must be confirmed on hardware.
- **Frame rate.** Every frame waits for the host's resume; the achievable PRF with K references is
  measured in `hw_loop.py`, not assumed.

## 9. Interfaces between the parts

These are the contracts the build lanes code against. A lane that finds one unworkable reports it;
it does not change it on its own.

**I1 Targets file** (`targets.py` writes, `references.py` / `steering.py` / `treat.py` read). One JSON
per site, `<site>_targets.json`:

| Key | Meaning |
|---|---|
| `phase` | (n,) normalised excursion phase grid, 0 = leaving rest (first inhalation), 1 = back at rest |
| `target_A_m` | (n, 3) the fiducial's position in the array frame A at each phase, metres |
| `home_A_m` | (3,) the fiducial at rest in A, metres (phase 0 / 1) |
| `T_AW` | 4x4 registration W -> A, metres; `registration_rms_m` its residual |
| `source` | the pigMotion CSV/JSON and the GE clip files it came from |

`targets.target_at(phase) -> (3,)` interpolates; phase outside [0, 1] is clipped.

**I2 Registration file** (`registration.py` writes). `registration_<HHMMSS>.json`: the commanded cloud
points in A (m), their located positions in W, T_AW, per-cloud residual (m), RMS. Before any cloud,
`registration.py geometry` writes `registration_geometry_<HHMMSS>.json` from the stated probe depth,
+x side and rotation sense (`source` = "stated geometry", T_AW = (I, (0, 0, -depth)), no clouds, no RMS).

**I3 References file** (`references.py` writes, `treat.py` reads). An `.npz` per site and K:
`wf` (K, n_ch, n_samples) int16, slot k = row k; `threshold` (K,) in the boards' distance units;
`phase` (K,) the medoid pulse's own phase (`bin_centre` also stored), NaN for rest; `is_rest` (K,) bool, exactly one True, at slot 0;
`target_A_m` (K, 3) from I1; plus the run file it came from, K, k_thr, the bin edges, and both rest
thresholds (D9).

**I4 Steering.** `steering.cube_locs()` -> (N, 3) metres, centred on 0, the treatment cube. Variant
(a): K partitions of N locations, partition k = `cube_locs() + target_A_m[k]`, uploaded in slot
order so partition index == reference slot. Variant (b): `cube_locs() + home_A_m` uploaded once;
offset for slot k = `target_A_m[k] - home_A_m`. Location i is the same phantom point in every
partition / offset.

**I5 sukesChip partition API** (Lane B delivers, `treat.py` uses), names as they are today:
`t.setSteeringLocPartitionParams(num_partitions, locs_per_partition, mem_idx0=0, active_part=0)`,
`t.uploadSteeringLocs(locs, units=...)` with all partitions concatenated, and
`feedback.steerToPartition(idx)` on the resume. Location index within a partition is preserved
across a switch. Any change to these signatures is reported, not assumed.
