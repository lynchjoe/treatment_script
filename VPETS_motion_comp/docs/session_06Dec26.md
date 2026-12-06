# Session of 6 December 2026: four lesions under breathing motion

What was run, why, and where the data is. Written for someone analysing the data who was not at
the bench. Numbers quoted here were read from the run files or logs on the day; anything marked
"not checked" was not.

All data is on the T7 drive, not in this repository:

- `/Volumes/T7/VPETS_motion/06Dec26/` (the day's runs; called `DAY/` below)
- `/Volumes/T7/VPETS_motion/calibration/` (arm calibrations and envelopes)
- `/Volumes/T7/VPETS_motion/checkout/06Dec26/` (hardware checks, logs of arm moves)

Code state: `origin/main` at `2c1789b` or later. The treatments ran on the commits between
`0be294c` and `c4b4f4f` (see "Code that ran" at the end).

---

## 1. Aim and outcome in one paragraph

One gel phantom on the UR5, moved through a breathing-like path (about 4 / 13 / 5 mm peak to
peak in array x / y / z, 4 s period, 1.6 s dwell at rest). The liver array fired the same
11,791 treatment pulses into a prescribed 1 cm cube at four places in the phantom, each with a
different firing rule: no compensation, VPETS-gated, VPETS-compensated with thresholds, and
VPETS-compensated firing always at the nearest reference. A B-mode sweep of the phantom was
recorded before and after; subtracting them shows all four lesions without manual segmentation.

| Lesion | Rule | Run file (in `DAY/`) | Pulses | Time, first frame to last pulse |
|---|---|---|---|---|
| site3 | uncompensated (`none`) | `treat_site3_none_partition_cavitate_162241.h5` | 11,791 | 119.0 s |
| site2 | compensated, thresholded (`comp`, rule `ratio`) | `treat_site2_comp_partition_cavitate_155707.h5` | 11,791 | 253.4 s |
| site4 | gated (`gated`, rule `ratio`) | `treat_site4_gated_partition_cavitate_163203.h5` | 11,791 | 683.9 s |
| site5 | compensated, always nearest (`comp`, rule `nearest`) | `treat_site5_comp_partition_cavitate_165756.h5` | 11,791 | 114.3 s |

---

## 2. Bench setup

- **Array:** liver array, 34 boards (board 33 is the trigger board), in the tank. 65 V / 5 A.
  Board 7 returns no steering location (masked receivers); board 17 has all receivers masked.
- **Arm:** UR5 at 192.168.1.12, phantom on a 17.5 cm rod.
- **Imager:** GE scanner, probe `cla_16C-D` in a holder coaxial with the array, recorded on the
  Linux machine (192.168.1.91) and copied to the Mac afterwards. Image 768 x 554 px,
  0.2308 x 0.2304 mm per px (column, row).
- **Axes, as stated by Joseph and confirmed by two guided 20 mm arm moves:** array +x = robot -x,
  array +y = robot -z (down), array +z = robot -y (away from the array).
- **Probe geometry, as stated by Joseph (not measured):** depth axis = array z; at probe angle 0
  the image lateral axis is array x with image LEFT = array +x; at 90 deg image left points
  along array -y (so pigMotion's flip-y is ON); the array focus is at 77.5 mm depth.
- **Clocks:** the Linux clock ran 65.04 to 65.20 s ahead of the Mac over the day
  (`DAY/clock_offset_*.json`, five measurements). Clips are linked to arm runs with these.

### Locations in the phantom

"Home" for a location is the arm pose at which that location sits at the array focus.

| Name | How it was reached | Calibration |
|---|---|---|
| site1 | fiducial at the focus (placed by hand) | `calibration_site1_06Dec26.json` |
| site2 | site1 + 15 mm along array +z | `calibration_site2_06Dec26.json` (`_treat_`: 35 mm/s limit; `_scan_`: +/-35 mm in y) |
| site3 | site2 + 30 mm along robot +x (array -x) | `calibration_site3_06Dec26.json` |
| site4 | site2 - 30 mm along robot x (array +x) | `calibration_site4_06Dec26.json` |
| site5 | site2 - 60 mm along robot x (array +x) | `calibration_site5_06Dec26.json` |

Only site1's calibration had the guided axis check; the others were derived from it by a
commanded move (same axes, new home; the `notes` field of each file says so). Move logs and
scripts: `checkout/06Dec26/shift_site*.py`, `shift_site*.log`.

In the sweep images (recorded with the phantom at site2's home) the lesions lie along the image
lateral axis, 30 mm apart. In probe lateral coordinates (image right positive):

| Lateral | Lesion |
|---|---|
| -30 mm | site3, uncompensated |
| 0 mm | site2, compensated (thresholded) |
| +30 mm | site4, gated |
| +60 mm | site5, compensated (always nearest) |

---

## 3. Chronology and what each data set is

### 3.1 Morning: partition firing test (empty tank)

Purpose: confirm that the boards fire the steering partition the host selects, while treating
at 100 Hz with the VPETS distance computation running, before any phantom was involved.
Script `hw_partition_fire.py`: 8 partitions (the cube shifted by k x a step in x and y), one
partition per second, three cycles, 2400 pulses at 35 MPa, one interrogation per 5 pulses.

Files in `checkout/06Dec26/`: `hw_partition_fire_*.json` / `.npz` and `partition_fire_*.log`.
Two cold rehearsals, then hot runs at 0.125 mm steps (twice; the second with a strobe trigger on
the treatment pulses, since removed from the script) and at 1 mm steps. Every run: 2400 / 2400
pulses at the scheduled row by the majority of boards, 23 / 23 partition switches correct.

### 3.2 Motion characterisation with pigMotion (site1)

Purpose: test the imaging route to compensation targets, as it would be used in vivo with no
robot. The arm made one breath per probe angle (identical breaths, no variation) while the GE
recorded; Joseph segmented the fiducial in pigMotion.

- Arm runs: `DAY/s2_site1_a{000,045,090,135}_resp-r1-9bc80b16_armonly_*.h5` (arm log only).
- Clips: `DAY/ge_site1/{000,045,090,135}_site1.{mp4,npz,appapi,ge.json}`; `.link.json` ties each
  clip to its arm run. The breath sits 22.9 to 26.3 s into each 45 s clip.
- pigMotion exports: `DAY/06Dec26_imager_loop.{csv,json}` (flip-y was left off by mistake),
  `06Dec26_imager_loop_yflip.{csv,json}` (the same export with y negated and flip-y set; derived
  by script, noted inside the json), `06Dec26_imager_loop_2.{csv,json}` (second segmentation,
  flip-y on).
- Registration: `DAY/registration_geometry_131313.json`. It is NOT from cavitation clouds: it is
  the stated probe geometry above (identity rotation, 77.5 mm shift along z).
- Comparison with the arm's logged motion (`targets.py arm-check`): `DAY/arm_check_*/`.
- Targets used for the compensated lesions: `DAY/targets_midpoint/site2_targets.json`, the mean
  of the two segmentations, home at the array focus.

What the comparison showed (as-used error = pigMotion targets against the arm's motion):

| Source | RMS | Peak |
|---|---|---|
| segmentation 1 (y flipped) | 1.81 mm | 3.10 mm |
| segmentation 2 | 2.09 mm | 3.56 mm |
| mean of the two (used) | 1.59 mm | 3.02 mm |

The x motion is under-measured (about 1.4 mm against the arm's 4.0 mm): the fiducial leaves the
0, 45 and 135 deg image planes mid-breath, so only the 90 deg view sees it there, and that view
does not measure x. The two segmentations differ from each other by 1.13 mm RMS. This error is in
the targets of both compensated lesions and was accepted knowingly.

### 3.3 Pre-treatment sweep

Purpose: a baseline B-mode volume to subtract the post-treatment one from. `lesion_scan.py scan`:
from site2's home the arm goes to -30 mm along array y, holds, sweeps to +30 mm at 2 mm/s, holds,
returns. The clip starts during the first hold and ends during the second.

- `DAY/scan_site2_pre_a000_*_145639.h5` + `DAY/ge_scanpre/`: first baseline. **Superseded**: the
  scanner settings were touched afterwards.
- `DAY/scan_site2_pre2_a000_*_154857.h5` + `DAY/ge_scanpre2/`: **the baseline to use.**

Each clip folder has `.link.json` and `.scan.csv` / `.scan.json` (per-frame phantom position from
the arm log; position from the clock alone is uncertain by 1 to 1.5 mm, see 3.8).

### 3.4 Reference runs (S3) and reference selection

Purpose: record the interrogation waveforms over 10 varied breaths (amplitude and period scaled
0.9 to 1.1 per breath), then choose the VPETS references offline. Interrogation pulses only
(0.4 us charge time), 100 Hz, raw waveforms saved; 10 s still at home first.

| Location | Run | References file |
|---|---|---|
| site2 | `s3_site2_resp-r1-38656baf_raw_100hz_151040.h5` | `site2_refs_K08_kthr3_kmot10.npz` |
| site4 | `s3_site4_resp-r1-38656baf_raw_100hz_163016.h5` | `site4_refs_K08_kthr3_kmot10.npz` |
| site5 | `s3_site5_resp-r1-38656baf_raw_100hz_165053.h5` | `site5_refs_K08_kthr3_kmot10.npz` |

site3 (uncompensated) has no reference run by design.

How the references are chosen (`references.py`): the rest reference is the medoid of the at-rest
pulses; pulses beyond the rest threshold are "in motion", grouped into breaths, given a phase
0..1, and cut into 7 equal phase bins; each bin's medoid is a reference (K = 8 with rest). Each
reference's target is the midpoint trajectory at that reference's phase; the steering table holds
the 280-point cube shifted to each target (8 partitions).

Thresholds, as finally used (`--k-thr 3 --k-thr-motion 10`): rest = mean + 3 std of the at-rest
distances; every in-motion reference = (mean + 10 std of the at-rest distances over the rest
reference's energy) x that reference's own energy. At site2 that is 0.24 (rest) and 0.70
(motion) of reference energy; two unrelated waveforms sit at 1 to 2.

Earlier threshold variants at site2, kept for the record and NOT used for treatment:
`site2_refs_K08_kthr3.npz`, `site2_refs_K08_kthr10.npz` (each reference's threshold from its own
phase bin's spread: far too loose, every pulse passes). The figures
`site2_refs_thresholds_*.png` and `site2_steering_K08.png` document that discussion.

Findings from the site2 reference run that matter for interpretation:

- Each in-motion reference is matched only in a narrow dip: about 3 pulses per breath for the
  mid-breath references (the phantom moves about 0.28 mm between pulses there), tens of pulses
  for the references near rest.
- With the final thresholds, 100 % of rest pulses and 39.5 % of in-motion pulses of that run
  would fire; the peak reference is found in 6 of 10 breaths (the smaller breaths never reach it).

### 3.5 The four treatments

Common to all four: `treat.py`, parameter set `cavitate` = 35 MPa by pressure (the boards choose
the charge time per location; largest queried 2.68 to 2.81 us at the peak partition, 1.44 us at
home), all 260 elements, 280-location cube (prescribed 10 mm, lattice spans about 8.7 mm), 10 ms
frame = one interrogation, the host's decision, then a treatment pulse or an idle slot. The cube
location advances by one every frame whether or not it fires. Every run starts with a capture
phase (6 breaths of interrogation only) before the treatment phase; treatment time is counted
from the first treatment frame. Arm path: varied breaths as in the reference runs.

**site2, compensated with thresholds** (15:58:34 to 16:03:03). Fire only if the best reference
(smallest distance / threshold) is under its threshold; steer to that reference's partition.
Dose target was 50 per location (14,000). The arm's path ended first: 11,791 pulses, per-location
counts 16 to 50 (median 45), 89 of 280 locations full. **This number, 11,791, became the dose for
the other three.** It fired on 44 % of frames against a predicted 70 %: the match to the rest
reference was much worse during treatment than in the reference run (typical rest frame at 0.8
to 0.9 of threshold against about 0.15), worst right after a treatment pulse early in the run,
and improving over the run. Frames by selected reference: rest 7475, slots 1 to 7: 1853, 857,
235, 157, 215, 395, 1122.

**site3, uncompensated** (16:23:44 to 16:25:49). Every frame fires at the home cube, in location
order, stopping at pulse 11,791 (42 full passes plus 31 locations). No reference run; the script
loads two arbitrary captured waveforms and logs distances that decide nothing (`--no-refs`).

**site4, gated** (16:33:08 to 16:44:39). Fire only when the rest reference is the best match and
under its threshold; always the home cube. Quota 42 or 43 per location (same dose map as site3).
Fired on 15.9 % of frames. Dose fractions reached at: 50 % 220 s, 90 % 397 s, 95 % 437 s,
99 % 509 s, 100 % 684 s. The long tail is a few locations whose turn rarely coincided with rest;
the firing rate also fell from about 27 % to 3 % over the run.

**site5, compensated, always nearest** (16:58:47 to 17:00:48). Every frame fires, at the
partition of the reference nearest in distance over reference energy; no threshold. Quota 42 or
43 per location. Frames by reference: rest 6321, slots 1 to 7: 677, 442, 245, 3535, 159, 231,
430. About 30 % of pulses went to the peak partition (slot 4): it has the highest energy, so it
wins in normalised distance whenever a waveform matches nothing well; many of those pulses were
not fired at the peak of the breath.

Differences between the four that are not the firing rule:

- **Dose map:** site2 is uneven (16 to 50 per location); the other three are 42 or 43 everywhere.
- **Capture matching limit:** site2 and site4 passed the original strict limit; site5 was run
  with `--sub-limit threshold` (a fresh waveform accepted if under the reference's own threshold)
  after two refusals. `params["sub_limit"]` is recorded only from site5's run onward.
- **Targets:** both compensated lesions use the same midpoint trajectory with its 1.6 mm RMS error.

All four: no faults, no stamp mismatches, no suspect pulses; longest frame gap 32 to 101 ms.

### 3.6 Run-file contents (treat runs)

HDF5, one file per run. Useful groups:

- `attrs["params"]` (JSON): everything the run was built from; `["treat"]` holds arm, variant,
  `decision_rule`, the parameter set, references file and thresholds, steering layout, charge-time
  check (`treat_ct`), and for the later runs `dose_match`, `no_refs`, `sub_limit`.
- `phases/capture/`: the capture's waveforms and `mref_reference/` (indices chosen, `d_sub`,
  `limit`, `ratio`, `threshold`).
- `phases/treat/frames/`: one row per frame: `host_t`, `fire`, `want`, `selected`, `nearest`,
  `slot`, `partition`, `loc`, `count`, `dist` (K distances), `valid`, `suspect`, stamps.
- `arm_log/` (top level, whole run): the arm's measured pose (`host_t`, `actual_tcp`,
  `commanded_tcp`, and the phantom point `p_m` in the array frame, 0 at home).
  `phases/<phase>/trajectory/` is the commanded path of that phase.

`decision_rule` reads `ratio` in site3's file too; the uncompensated arm ignores it.

Treatment time = `host_t` of the last fired frame minus `host_t` of the first frame.

### 3.7 Post-treatment sweep

Same sweep as 3.3 from site2's home, after all four treatments:
`DAY/scan_site2_post_a000_*_170125.h5` + `DAY/ge_scanpost/`.

### 3.8 Alignment and difference volume

`lesion_scan.py align` on `ge_scanpre2` and `ge_scanpost`:
`DAY/scan_aligned/000_scanpre2__000_scanpost.aligned.npz` (and a quick-look `.png`). It holds
`pre`, `post` (uint8) and `diff` = post - pre (int16) on a common slice grid `grid_mm` (0.1 mm
steps along the sweep, in phantom coordinates), `mm_per_px`, and the residual shift found by image
correlation: -0.024 mm (so the arm's repeatability made the clock uncertainty moot here).

Lesions are hypoechoic, so pre - post is positive in them.

### 3.9 Figure and first-pass volumes

`lesion_figure.py` (in this repo) block-averages pre - post to about 0.5 mm voxels, smooths it
(1.5 voxels) and takes the connected region above 15 grey levels near each lesion's lateral
position. Output: `DAY/figures/four_lesions_3d_v3.png` (v1 and v2 are earlier renderings of the
same data).

| Lesion | Volume | Extent along the motion axis (array y) | Depth of centre |
|---|---|---|---|
| uncompensated | 1.53 cm^3 | -15.7 to +5.8 mm | 74.3 mm |
| compensated, thresholded | 1.39 cm^3 | -6.2 to +6.3 mm | 74.1 mm |
| gated | 1.23 cm^3 | -6.7 to +5.3 mm | 75.4 mm |
| compensated, always nearest | 1.34 cm^3 | -8.2 to +10.8 mm | 75.1 mm |

These are a first look, not an analysis: the threshold is a judgement and the volumes move with
it; loss of echogenicity is a proxy for damage; the lesion centres sit about 3 mm shallower than
the stated 77.5 mm focus depth.

---

## 4. Files to ignore or treat with care

- **Aborted or refused runs** (small `.h5` files, kept, never deleted):
  `s3_site2_*_150513.h5`, `s3_site2_*_151018.h5` (a stalled prompt and a collision of two
  processes; nothing transmitted); `treat_site2_*_155212.h5` (capture matching refused with a
  2-breath capture), `treat_site2_*_155613.h5` (arm in protective stop at connect);
  `treat_site3_*_161819.h5` (array stalled at connect), `treat_site3_*_162212.h5` (charge-time
  check refused an unused partition); `treat_site5_*_165234.h5`, `treat_site5_*_165342.h5`
  (capture matching refused). None of these delivered a treatment pulse. Their captures did
  deliver interrogation pulses.
- **`ge_scanpre/`**: superseded baseline (3.3).
- **`arm_check_trial*/`**: diagnostic runs made with a loosened tolerance set by hand;
  `arm_check_midpoint/` is the one made by the committed code.
- **`06Dec26_imager_loop.csv`**: y has the wrong sign (flip-y off); use the `_yflip` copy.

---

## 5. Known limits of this data set

- The registration is stated geometry, not measured. A tilted or off-axis probe holder, or a
  wrong focus depth, would not have been detected. The 3 mm depth offset of the lesions may be
  that, or pre-focal lesion formation; not investigated.
- Targets for compensation carry the pigMotion error (3.2), mostly a shortfall in x.
- The interrogation follows the previous treatment pulse by about 6 ms; site2's run shows the
  treatment disturbs the reference match (3.5). Whether that is residual bubbles, tank
  reverberation or the tissue changing was not determined.
- The thresholded-compensated lesion's dose is uneven and its run ended on the arm path, not on
  the dose.
- The gated arm's time to 100 % is dominated by a tail; time to 99 % (509 s) is also recorded.
- One phantom, one lesion per rule: no repeats.
- No gross sectioning yet; the B-mode volumes are the only readout so far.

---

## 6. Code that ran

Commits on `main` (all pushed):

| Commit | What |
|---|---|
| `b7285f4` | `hw_partition_fire.py` (morning test) |
| `0be294c` | pressure firing and 10 ms frame in `treat.py`; home-floor thresholds and `ratio` rule; geometric registration; midpoint targets; `lesion_scan.py` |
| `0545002` | capture lengthened to 6 breaths (site2's treatment ran on this) |
| `4351ec9`, `3f78fac`, `910e102` | dose options and `--no-refs` (site3 ran on `910e102`) |
| `01a0fbb` | `--stop-at-fires` for any arm (site4 ran on this) |
| `1091620`, `3dfc317`, `c4b4f4f` | rule `nearest`, `--sub-limit` (site5 ran on `c4b4f4f`) |
| `2c1789b` | `lesion_figure.py` |

sukesChip was not committed: the partition / one-shot / stamp changes the boards and host ran on
are staged in `~/research/sukesChip` (branch `array-code-speedups-ai`) and its client submodule.

Exact commands are at the top of each `DAY/*.log` only implicitly (the logs hold the scripts'
output); the arguments of every run are in its run file's `attrs["params"]`.
