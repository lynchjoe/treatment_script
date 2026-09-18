# sukesChip issues found in the liver_dose_2026 data

Three problems in `sukesChip`, found while looking at the first steered
acquisitions of this experiment. All three are in that repository, not in the
scripts here. Written 18 September 2026.

## The data these were found in

| | |
|---|---|
| Steered | `save_data/liver_dose_PPL_15_reg_loc_01_{0..29}.h5` — 30 bulk files, 280 pulses x 260 elements x 1992 samples each |
| Fixed location | `save_data/liver_dose_PPL_15_test_loc_01_0.h5` — 100 pulses, fired at (0, 0, 0) |
| Common | `schema_version` 2, `LIVER_ARRAY`, 5 MHz acquisition, reclen 1992, ADC gain 3 dB |
| Steered run | `volume_treatment`, PPL 30, 280 locations, 500 Hz PRF |

The two runs differ only in whether the focus moves. That is what makes the
first issue diagnosable: the fixed-location run is the control.

---

## 1. Per-element DC offset on steered acquisitions

**Every pulse but the first in a steered run carries a large, constant,
per-element baseline offset. A fixed-location run does not.**

Per-element DC (each element's mean over its own record):

| | spread across elements | same, from the median | worst single trace |
|---|---|---|---|
| Steered | 49.0 counts | 49.0 counts | +375.2 |
| Fixed | 0.40 counts | 0.53 counts | — |

A factor of roughly 120. It is a genuine baseline shift, not a few large
samples pulling an average:

- The mean-derived and median-derived spreads agree to 0.05 counts.
- On the worst trace (file `_0`, pulse 29, element 2) the record's eight block
  means are 374.5, 375.6, 375.9, 374.9, 375.1, 375.5, 375.0, 375.3 — constant
  from the first sample to the last, no drift and no step.
- 73% of all (pulse, element) pairs sit more than 5 counts off zero.

It renders as horizontal streaks across a wavefield view, and as vertically
displaced traces in a per-element view.

### What points at a carried-over DC estimate

- **Only the very first pulse of the whole run is clean.** File `_0` pulse 0
  has 1 of 260 elements affected. Pulse 0 of files `_1`, `_2` and `_3` has
  176, 176 and 177 — so the state survives the bulk-write boundary and is not
  reset per file.
- The per-element pattern is **uncorrelated between pulses** (mean r = -0.002
  over 40 pulses, range -0.298 to +0.349), so it is not a fixed hardware
  offset.
- A fixed-location run is clean because every pulse is acoustically identical,
  so an estimate carried from the previous pulse is still correct. Steering to
  a new location each pulse makes that estimate wrong by whatever changed.

`fpga_ops` bit `0x02` is `disable_auto_dc_offset_subtraction`, so automatic DC
subtraction is on unless it is cleared. Note that both constraints documented
in `sukesChip/CLAUDE.md` §3.5 are satisfied by this run — sampling frequency
5 MHz is under the 12.5 MHz limit and reclen 1992 is under 8192 — so this is a
distinct failure from the one written up there.

**To confirm:** set `fpga_ops` bit `0x02` and take a short steered
acquisition. If the per-element DC spread drops to the fixed-location run's
0.4 counts, that is the mechanism.

**Existing data is recoverable.** The offset is a pure per-element constant, so
subtracting each trace's own mean removes it without touching AC content
(measured: per-element standard deviation changes by 1.9e-06 counts). The
viewer has a "De-mean" toggle for this. That is a display and analysis
workaround, not a fix — the offset should not be there.

---

## 2. Per-pulse steering provenance is corrupt in schema v2 files

The datasets that record where each pulse was actually steered are unusable, so
a pulse cannot be mapped back to its treatment location from the file.

In `liver_dose_PPL_15_reg_loc_01_0.h5`:

- **`steered_loc_m`**, shape (280, 260, 3): **42.3% non-finite** — 92,440 NaN
  of 218,400 values.
- **`steering_idx`**, shape (280, 260): **65,506 of 72,800 values fall outside
  the valid range** [-2, 279]. The out-of-range values look like two 16-bit
  fields read as one 32-bit word — the most common are 65537 (`0x00010001`),
  65536 (`0x00010000`), 131074 (`0x00020002`) and 131073 (`0x00020001`). One
  value reads 4294967293, which is -3 as unsigned.

`uploaded_steering_locs_m` is correct: 280 rows, all finite, matching the run's
280 locations.

Schema v2 documents `steering_idx` as a table row, or -1 for a fixed coordinate
and -2 for a memidx/zeroed-phase fire. Nothing in that range explains the
observed values.

**Impact.** For a dose study this is the difference between knowing and not
knowing which location received which pulse. The steering order is recoverable
from the script's `rng_seed` for now, but only because the order happens to be
reproducible — that is not a substitute for the file recording it.

---

## 3. `generateGainCurveFromRcvData` is an unfinished stub

`Transducer.generateGainCurveFromRcvData` (`histotripsy/server/arrayServer.py`)
has a full signature — `acq_gain_setting`, `allow_clipping`,
`clipping_min_db_cutoff`, `do_upload`, `do_save` — but its body references
`cmd_id`, `focal_pressure` and `units`, none of which are parameters of the
function or names at module scope. It raises `NameError: cmd_id` on the fourth
statement, and the body ends in `pass`. Its own TODO says it is unfinished.

Anyone reaching for it has to fall back on building the curve by hand through
`beginGainCurveDef` / `setGainCurveVal` / `endGainCurveDef` /
`uploadAdcGainCurves`. Either finish it or raise `NotImplementedError` so it
fails honestly.

---

## Reader-side note, not a sukesChip bug

Schema v2 renamed `sf_mhz` to `samp_freq_mhz` and `array_coords` to
`array_coords_m`. A reader keyed on the v1 names does not fail — it silently
degrades, which is how `visualize_wfs.py` ended up plotting against sample
index instead of time. Files carry `schema_version`, so readers here should
branch on it rather than probing for names.

Separately, a reader that decides a dataset is per-pulse by comparing its first
axis to the pulse count will misclassify `uploaded_steering_locs_m` whenever the
location count equals the pulses per bulk file. This run hits that exactly: 280
locations, 280 pulses per file.
