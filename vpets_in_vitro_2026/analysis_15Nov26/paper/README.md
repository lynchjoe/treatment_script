# Manuscript figures: scripts, tables and raw files

Five figures for the VPETS in vitro manuscript (data of 15 Nov 2026), built in two stages.

- `derive_<name>.py` reads raw runs, the analysis cache and the analysis scripts, and writes one small table per figure into `derived/`.
- `fig_<name>.py` reads only `derived/` and imports only numpy, matplotlib and `paper_style` (`fig_method_comparison.py` also imports the standard-library `os` to read one flag). Each writes `figures/<name>.png` (600 dpi) and `.pdf`.
- `paper_style.py` holds every path, size and colour. Paths are overridable by environment variables: `VPETS_PAPER_RAW` (default `/Volumes/T7/VPETS_invitro`), `VPETS_PAPER_CACHE`, `VPETS_PAPER_ANALYSIS`, `VPETS_PAPER_DERIVED`, `VPETS_PAPER_FIGS`.
- Logged arm positions and rotation vectors are converted to the element-table frame in one place, `paper_style.to_element_frame` (lateral x and y negated).

Run with `~/.venvs/vpets_in_vitro/bin/python fig_<name>.py`. All five figure scripts were run with the raw, cache and analysis paths pointing at nonexistent folders and completed from `derived/` alone.

| Figure | Name | Derive script | Figure script | Derived table |
|---|---|---|---|---|
| 1 | `exp1_resolution` | `derive_exp1_resolution.py` | `fig_exp1_resolution.py` | `derived/exp1_resolution.npz` |
| 2 | `exp2_home` | `derive_exp2_home.py` | `fig_exp2_home.py` | `derived/exp2_home.npz` |
| 3 | `method_comparison` | `derive_method_comparison.py` | `fig_method_comparison.py` | `derived/method_comparison.npz` (+ `derived/method_comparison_edge_track.csv`, used by the derive stage only) |
| 4 | `speckle_tradeoff` | `derive_speckle_tradeoff.py` | `fig_speckle_tradeoff.py` | `derived/speckle_tradeoff.csv` |
| 5 | `exp3_stationary_focus` | `derive_exp3_stationary_focus.py` | `fig_exp3_stationary_focus.py` | `derived/exp3_stationary_focus.npz` |
| extra | `resp_timeseries` | `derive_resp_timeseries.py` | `fig_resp_timeseries.py` | `derived/resp_timeseries.npz` |
| extra (draft) | `exp3_gates` | `derive_exp3_gates.py` | `fig_exp3_gates.py` | `derived/exp3_gates.npz` |

Other files:

- `captions.md`: draft captions and notes for all five figures.
- `methods_answers.md`, `methods_arm_noise.md`: facts for the Methods section (reference waveforms, thresholds, run parameters, arm-log noise, timing-slip fractions, scanner, latency).
- `derive_exp1_crossings.py` -> `derived/exp1_crossings_all_runs.csv`, `derived/exp1_crossings_holds.csv`, `exp1_crossings_table.md`: experiment 1 crossings at 3, 5 and 10 SD for all 17 sweeps and the holds against those lines; numbers only, no figure. Reads every `exp1/15Nov26/exp1_*.h5`.
- `check_method_comparison_departure.py` -> `method_comparison_departure_check.md`, `derived/method_comparison_departure.npz`: how the Figure 3 rows move under two alternative definitions of a breath's logged departure; not a figure stage.
- `derive_arm_noise.py`: prints the arm-log rest-noise table of `methods_arm_noise.md`; not a figure stage.
- `check_exp2_home_rests.py`: print-only diagnostic behind the caption note on the 6.1 Hz oscillation in Figure 2; not a figure stage (reads run B's raw file).
- `figures/method_comparison_as_published.*`: Figure 3 with the edge tracker scored from its first image, written only when `VPETS_PAPER_AS_PUBLISHED=1`; not the manuscript figure.

The derive stage depends on the analysis folder (`..`: `sweep_first_look.py`, `holds_first_look.py`, `exp1_report.py`, `resp_vpets_study.py`, `onset_vpets.py`, `speckle_compare.py`, `edge_tracker.py`, `edge_region_study.py`, their tables) and its `cache/`. Copying `paper/` alone is enough to redraw the figures, not to re-derive them.

## Figure 1: `exp1_resolution`

## `exp1_resolution`: provenance

| Stage | File |
|---|---|
| Derive script | `derive_exp1_resolution.py` (imports `sweep_first_look.load_run`, `holds_first_look.load_holds`, `exp1_report.crossings` / `hold_thresholds` from `paper_style.ANALYSIS_DIR`) |
| Derived table | `derived/exp1_resolution.npz` (about 0.06 MB; keys listed in the derive script's docstring) |
| Figure script | `fig_exp1_resolution.py` (reads only the derived table; numpy, matplotlib, `paper_style`) |
| Figure | `figures/exp1_resolution.png` (600 dpi), `figures/exp1_resolution.pdf` |
| Caption draft | `captions_exp1_resolution.md` |

    ~/.venvs/vpets_in_vitro/bin/python derive_exp1_resolution.py
    ~/.venvs/vpets_in_vitro/bin/python fig_exp1_resolution.py

### Raw files read (relative to `/Volumes/T7/VPETS_invitro`, opened read-only)

| Panel | File |
|---|---|
| (a) axial z sweep | `exp1/15Nov26/exp1_stair-axial-sweep-r1-d67e72ad_live_100hz_093513.h5` |
| (b) lateral y sweep | `exp1/15Nov26/exp1_stair-lateral-y-sweep-r1-7a63b1e6_live_100hz_100826.h5` |
| (c) lateral x holds | `exp1/15Nov26/exp1_stair-lateral-x-r1-e00679de_live_100hz_114739.h5` |
| (d) rotation holds | `exp1/15Nov26/exp1_stair-rotation-r1-11d8c3e0_live_100hz_120058.h5` |

### Other inputs

- `../exp1_resolution_table.csv` (written by `../exp1_report.py`): only for the all-run ranges in
  the caption (`all_ranges` in the table); not drawn.
- No cache file is used.

### Frame correction

`paper_style.to_element_frame` is applied in `derive_sweep` (logged position before projecting on
the sweep axis; the side of home of each crossing) and `derive_holds` (logged fiducial position or
rotation vector of each hold; the planned level). Motion axes found in `trajectory_meta`: axial
(0, 0, 1), lateral y (0, 1, 0), lateral x (1, 0, 0), rotation (0, 0, 1). The correction therefore
flips the sign of the lateral y and lateral x offsets and leaves axial z and the rotation angle
(about axial z) as logged.

## Figure 2: `exp2_home`

## `exp2_home`: provenance

| Stage | File |
|---|---|
| Derive script | `derive_exp2_home.py` (imports `resp_vpets_study.load`, `home_study` from `paper_style.ANALYSIS_DIR`) |
| Derived table | `derived/exp2_home.npz` (about 0.1 MB) |
| Figure script | `fig_exp2_home.py` (reads only the derived table; numpy, matplotlib, `paper_style`) |
| Figure | `figures/exp2_home.png` (600 dpi), `figures/exp2_home.pdf` |
| Caption draft | `captions_exp2_home.md` |
| Diagnostic (not a figure stage) | `check_exp2_home_rests.py`: per-rest oscillation of run B and arm log against plan; reads the derived table and the raw run B file (`arm_log`, `phases/test/trajectory`) under `VPETS_PAPER_RAW`; prints only |

    ~/.venvs/vpets_in_vitro/bin/python derive_exp2_home.py
    ~/.venvs/vpets_in_vitro/bin/python fig_exp2_home.py

### Cache files read (by `resp_vpets_study.load`, from `../cache/`)

- `resp_run_A.npz`, `resp_run_B.npz`: pulse times, phase, arm log
- `resp_gram_AA.npy`, `resp_gram_BB.npy`, `resp_gram_AB.npy`: pulse-to-pulse inner products

`resp_vpets_study` builds the cache path from its own location, so `VPETS_PAPER_CACHE` does not
redirect this figure; move the cache together with the analysis scripts.

### Raw files behind the caches (via `../resp_gram.py`; relative to `/Volumes/T7/VPETS_invitro`)

- Run A: `exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5`
- Run B: `exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5`

The raw drive is not needed to rebuild the figure from the cache.

### Contents of `derived/exp2_home.npz`

| Key | Shape | Meaning |
|---|---|---|
| `t_s` | (6480,) | pulse time, s from the start of run B's motion phase |
| `disp_mm` | (6480,) | logged 3-D displacement from home, mm (arm log looked up at pulse time + 5 ms) |
| `dist` | (6480,) | normalized distance to run A's medoid |
| `breath` | (6480,) | breath index, -1 at rest |
| `directions` | (2,) | "A->B", "B->A" (reference -> test) |
| `mu_rest`, `sigma_rest`, `med_home_mm`, `n_rests`, `n_breaths` | (2,) | per direction |
| `k` | (4,) | 3, 5, 10, 20 SD |
| `thr`, `home_frac`, `rests_half`, `rests_any`, `away_frac`, `farthest_mm` | (2, 4) | rows of `home_study`, per direction and k |
| `home_mm`, `away_mm`, `lag_s` | scalar | `HOME_MM`, `AWAY_MM`, `LAG_S` of the analysis |

## Figure 3: `method_comparison`

## `method_comparison`

| | |
|---|---|
| Derive | `derive_method_comparison.py` (needs the raw drive for the edge rows) |
| Figure | `fig_method_comparison.py` -> `figures/method_comparison.{png,pdf}` (edge dz_i measured from its mean over the rest frames). With `VPETS_PAPER_AS_PUBLISHED=1` it also writes `figures/method_comparison_as_published.{png,pdf}` (edge dz_i measured from the first image) |
| Derived table | `derived/method_comparison.npz`; `derived/method_comparison_edge_track.csv` (dz_i per video frame at T = 0.25; written by the derive script, reused if present, read only by the derive script) |
| Departure rule | `derive_method_comparison.departure_index`: last rise through 0.05 mm of the logged distance from that rest's own median position; shared with `resp_timeseries`. `VPETS_PAPER_OLD_DEPARTURE=1` (derive and fig scripts) uses the distance from home and writes `derived/method_comparison_old_departure.npz` / `figures/method_comparison_old_departure.{png,pdf}` instead |
| Record of the rule change | `check_method_comparison_departure.py` -> `method_comparison_departure_check.md`, `derived/method_comparison_departure.npz` (old rule, old rule without the 7 misplaced breaths, two candidate rules) |
| Caption | `captions_method_comparison.md` |

Run, in order:

    ~/.venvs/vpets_in_vitro/bin/python derive_method_comparison.py
    ~/.venvs/vpets_in_vitro/bin/python fig_method_comparison.py
    VPETS_PAPER_AS_PUBLISHED=1 ~/.venvs/vpets_in_vitro/bin/python fig_method_comparison.py   # both figures

The figure script reads only `derived/method_comparison.npz`.

Analysis code imported by the derive stage (`paper_style.ANALYSIS_DIR`): `onset_vpets.py`,
`resp_vpets_study.py`, `speckle_compare.py`, `edge_tracker.py`, `edge_region_study.py`.

Analysis tables read: `edge_track_image18_aligned.csv` (T = 0.5 track, both time alignments, rest
frames), `edge_regions.csv` (T = 0.5 regions), `resp_vpets_regions.csv`. The speckle region entries
are no longer read from `speckle_compare.csv`: they are computed by `speckle_compare.exp2_config`
with the re-zero instant of the departure rule (under `VPETS_PAPER_OLD_DEPARTURE=1` they equal that
table's 4 x 7 columns).

Cache files read (`paper_style.CACHE_DIR`): `resp_run_A.npz`, `resp_run_B.npz`, `resp_gram_AA.npy`,
`resp_gram_BB.npy`, `resp_gram_AB.npy`, `speckle_tracks_142820.npz`, `speckle_tracks_143404.npz`.

Raw files, relative to `/Volumes/T7/VPETS_invitro` (`paper_style.RAW_DIR`):

- `exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5` (run A) and
  `exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5` (run B): VPETS and speckle, through the cache.
- `exp2/15Nov26/exp2_resp-r1-9700ca15_armonly_141834.h5`: arm log and planned breaths of the filmed
  run; read directly (departure, logged displacement at detection, T = 0.25 regions).
- `exp2/vpets/2026_NOV/15/Image18.wmv`: scanner recording; read directly for the T = 0.25 track
  (needs `/opt/homebrew/bin/ffmpeg`), and the source of the T = 0.5 tables.

Notes on the derive stage:

- `edge_tracker.track` has no threshold argument; the derive script swaps
  `edge_tracker.interface_position` for a copy with the requested T while tracking (checked: at
  T = 0.5 this reproduces `edge_track_image18.csv` to its 4 printed decimals).
- `edge_region_study.region_rows` reads the rest noise from its module constant; the derive script
  sets it to the T = 0.25 value for the call and restores it.
- `speckle_compare.exp2_config` calls `speckle_compare.relative_tracks`; the derive script swaps in
  `derive_method_comparison.relative_tracks` (same computation, departure of `departure_index`) for
  the call and restores it.
- Per-breath arrays: `disp_mm` (from home), `disp_rest_mm` (from the rest position), `delay_ms`,
  `breath_run` ("A", "B", "F" = filmed), `breath_no` (1-based). `*_excl` are the row statistics
  without the breaths in `unrepaired` (run A breath 13).
- Table layout: `row_*`, `disp_*`, `delay_*`, `n_*`, `alt_*` have one entry per (method, variant,
  threshold); `reg_*` one per (method, variant, k); `edge_*` one per edge variant. Edge variants
  "T = 0.5" and "T = 0.25" are scored from the rest mean; "T = 0.5, as published" and
  "T = 0.25, as published" from the first image (rows only; the region study does not depend on
  the zero). A further edge threshold is added by appending to `EDGE_VARIANTS`.

## Figure 4: `speckle_tradeoff`

## `speckle_tradeoff`

| | |
|---|---|
| Derive | `derive_speckle_tradeoff.py` (needs the raw drive for the two transfer records) |
| Figure | `fig_speckle_tradeoff.py` -> `figures/speckle_tradeoff.{png,pdf}` |
| Derived table | `derived/speckle_tradeoff.csv` (25 rows: `n_sub, n_el, acquisition_ms, transfer_ms, compute_ms, total_ms, noise_mm, rf_bytes, rate_MB_s, transfer_planning_ms, total_planning_ms`) |
| Caption | `captions_speckle_tradeoff.md` |

Run, in order:

    ~/.venvs/vpets_in_vitro/bin/python derive_speckle_tradeoff.py
    ~/.venvs/vpets_in_vitro/bin/python fig_speckle_tradeoff.py

The figure script reads only `derived/speckle_tradeoff.csv`. Its time axis is labelled "Modelled time
per estimate": `total_ms` = modelled acquisition + (measured bulk rate x byte count) + measured
computation.

Analysis table read: `speckle_compare.csv` (columns `n_sub, n_el, acquisition_ms, compute_ms,
rf_bytes, noise_mm`; its `transfer_ms` is used only to check the 37 MB/s recomputation). That table
is written by `speckle_compare.py` from `speckle_latency.csv` (`speckle_latency.py`) and the cache
files `cache/speckle_tracks_142820.npz`, `cache/speckle_tracks_143404.npz` (`speckle_tracks.py`).
No analysis code is imported.

Raw files, relative to `/Volumes/T7/VPETS_invitro` (`paper_style.RAW_DIR`):

- `checkout/14Nov26/transfer_140722.json` and `checkout/14Nov26/transfer_144627.json`: measured
  bulk readout rate (`result.MB_per_s`, 85.03 and 86.73 MB/s); read directly.
- `exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5` and
  `exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5`: rest noise, through the speckle cache
  and `speckle_compare.csv`.

## Figure 5: `exp3_stationary_focus`

## `exp3_stationary_focus`: provenance

| Stage | File |
|---|---|
| Derive script | `derive_exp3_stationary_focus.py` (own waveform routine for the medoid and median references; imports `onset_vpets.first_run`, `N_CONSEC`, `K_ONSET` and `speckle_compare.noise_mm` from `paper_style.ANALYSIS_DIR`) |
| Derived table | `derived/exp3_stationary_focus.npz` (about 0.26 MB; keys listed in the derive script's docstring) |
| Figure script | `fig_exp3_stationary_focus.py` (reads only the derived table; numpy, matplotlib, `paper_style`) |
| Figure | `figures/exp3_stationary_focus.png` (600 dpi), `figures/exp3_stationary_focus.pdf` |
| Caption draft | `captions_exp3_stationary_focus.md` |

    ~/.venvs/vpets_in_vitro/bin/python derive_exp3_stationary_focus.py     # about 2 min, reads 2 x 1.5 GB
    ~/.venvs/vpets_in_vitro/bin/python fig_exp3_stationary_focus.py

### Raw files read (relative to `/Volumes/T7/VPETS_invitro`, opened read-only)

- `exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_144756.h5`: the plotted run
- `exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_145013.h5`: caption numbers only (repeat)

From each: `phases/reference/wfs/interrogation` and `phases/test/wfs/interrogation` (waveforms),
`phases/test/board_t`, `phases/test/segments/host_t_after`, the `stream_result` attributes of both
phases, `arm_log/host_t`, `p_m`, `rotvec`.

### Cache files read (from `paper_style.CACHE_DIR`, default `../cache/`)

- `speckle_tracks_144756.npz`, `speckle_tracks_145013.npz`, written by `../speckle_tracks.py`
  (arrays used: `cfg`, `motion_t`, `motion_d_m`, `still_d_m`; layout row with `cfg` = (4, 7)).

### Notes

- Time zero is `phases/test` `stream_result.t_first` (start of the motion trajectory on the arm
  clock); pulse time = `host_t_after[0] + board_t[:, 0] - board_t[0, 0] + 5 ms`, the same pulse
  times as `motion_t` in the cache (asserted).
- `raw_l2_trace.load_trace` is not used because its reference is the per-sample median; the
  derive script computes both references in one pass and its median-reference detections reproduce
  the +5 ms rows of `../onset_vpets_output.txt`.
- Importing `onset_vpets` / `speckle_compare` also imports `resp_vpets_study`, which only defines
  constants at import; none of their hard-coded `/Volumes/T7` paths is used.

## Additional figure: `resp_timeseries`

### Figure: `resp_timeseries`

| | |
|---|---|
| Derive | `derive_resp_timeseries.py` (needs the raw drive for the arm log of the filmed run) |
| Figure | `fig_resp_timeseries.py` -> `figures/resp_timeseries.{png,pdf}` (reads only the derived table; numpy, matplotlib, `paper_style`) |
| Derived table | `derived/resp_timeseries.npz` (about 0.5 MB; keys listed in the derive script's docstring) |
| Caption draft | `captions_add_resp_timeseries.md` |

Run, in order:

    ~/.venvs/vpets_in_vitro/bin/python derive_resp_timeseries.py
    ~/.venvs/vpets_in_vitro/bin/python fig_resp_timeseries.py

The figure script was run with `VPETS_PAPER_RAW`, `VPETS_PAPER_CACHE` and `VPETS_PAPER_ANALYSIS`
pointing at nonexistent folders and completed from `derived/` alone.

Code imported by the derive stage: `derive_method_comparison.py` of this folder (`load_edge`,
`departures`, `run_departures`, `relative_tracks`, `SPECKLE_LAYOUT`, `EDGE_VARIANTS`; imported, not
run; the departure rule is its `departure_index`, and `VPETS_PAPER_OLD_DEPARTURE=1` switches both
scripts of this figure to the earlier rule, writing `resp_timeseries_old_departure.*`) and through it, from
`paper_style.ANALYSIS_DIR`: `resp_vpets_study.py` (`load`, `home_study`), `onset_vpets.py`
(`first_run`, `DEPART_MM`, `SEARCH_S`, `N_CONSEC`, `LAGS_S`), `speckle_compare.py`
(`noise_mm`), `edge_tracker.py` (`load_arm`, `onset_delays`),
`edge_region_study.py` (imported only).

Tables read:

- `../edge_track_image18_aligned.csv`: T = 0.5 edge track, "shape" alignment (`t_arm_shape_s`),
  rest frames (through `derive_method_comparison.load_edge`).
- `derived/method_comparison_edge_track.csv`: read by `load_edge` for its T = 0.25 variant, which
  this figure does not use. If the file is missing, `load_edge` re-tracks the scanner video
  (`exp2/vpets/2026_NOV/15/Image18.wmv`, needs `/opt/homebrew/bin/ffmpeg`) and writes it.
- `derived/exp2_home.npz` and `derived/method_comparison.npz`: read only to assert that the VPETS
  series and threshold, and the per-breath detections of all three methods, are identical to those
  behind Figures 2 and 3.

Cache files read (`paper_style.CACHE_DIR`): `resp_run_A.npz`, `resp_run_B.npz`, `resp_gram_AA.npy`,
`resp_gram_BB.npy`, `resp_gram_AB.npy` (VPETS), `speckle_tracks_143404.npz` (speckle, run B).

Raw files, relative to `/Volumes/T7/VPETS_invitro` (`paper_style.RAW_DIR`):

- `exp2/15Nov26/exp2_resp-r1-9700ca15_armonly_141834.h5`: arm log and planned breaths of the
  filmed run; read directly (opened read-only).
- `exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5` (run A, home reference) and
  `exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5` (run B, plotted): through the cache only.
- `exp2/vpets/2026_NOV/15/Image18.wmv`: source of the edge track table; not opened.

Notes:

- Run B stretch: breaths 6 to 10, window 21.2 to 44.8 s (`B_BREATHS`, `B_WINDOW_S`), as Figure 2.
  Filmed-run stretch: chosen by the derive script (five consecutive filmed breaths with the closest
  sorted peak excursions): breaths 17 to 21, window 67.12 to 90.72 s.
- Pulse-to-arm clock lag +5 ms (`onset_vpets.LAGS_S[1]`), as in Figures 2 and 3.
- `paper_style.to_element_frame` is applied to the logged positions of both runs (`b_pos_mm`,
  `e_arm_pos_mm`); the speckle estimate is stored as returned (element-table frame).

## Additional figure (draft): `exp3_gates`

### DRAFT figure: `exp3_gates`

### `exp3_gates`: provenance

| Stage | File |
|---|---|
| Derive script | `derive_exp3_gates.py` (own waveform routine: whole-record medoid of the still recording, per-gate distances; imports `onset_vpets.first_run`, `N_CONSEC`, `K_ONSET`, `DEPART_MM`, `SEARCH_S` and `resp_vpets_study.progress` from `paper_style.ANALYSIS_DIR`) |
| Derived table | `derived/exp3_gates.npz` (about 1.1 MB; per-pulse per-gate distances of the four runs, no waveforms; keys listed in the derive script's docstring) |
| Figure script | `fig_exp3_gates.py` (reads only the derived table; numpy, matplotlib, `paper_style`) |
| Figure | `figures/exp3_gates.png` (600 dpi), `figures/exp3_gates.pdf` |
| Caption draft, table, takeaway | `captions_add_exp3_gates.md` |

    ~/.venvs/vpets_in_vitro/bin/python derive_exp3_gates.py     # about 6 min, reads 4 x 1.5 GB
    ~/.venvs/vpets_in_vitro/bin/python fig_exp3_gates.py

The figure script was run with `VPETS_PAPER_RAW`, `VPETS_PAPER_CACHE` and `VPETS_PAPER_ANALYSIS`
pointing at nonexistent folders and completed from `derived/` alone.

#### Raw files read (relative to `/Volumes/T7/VPETS_invitro`, opened read-only)

- `exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_144756.h5`: tilt about the focus, the plotted run
- `exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_145013.h5`: tilt about the focus, repeat (table only)
- `exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5`: respiration run A (control; the plotted breath)
- `exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5`: respiration run B (control; table only)

From each: `phases/reference/wfs/interrogation` and `phases/test/wfs/interrogation` (waveforms),
`phases/test/board_t`, `phases/test/segments/host_t_after`, the `events_json` attribute of
`phases/test` (`rx_start_s`, `fs_hz`), the `stream_result` attributes of both phases,
`arm_log/host_t`, `p_m`, `rotvec`. No cache file is read.

#### Notes

- Pulse time = `host_t_after[0] + board_t[:, 0] - board_t[0, 0] + 5 ms`; time zero is
  `phases/test` `stream_result.t_first`.
- Logged positions and rotation vectors pass through `paper_style.to_element_frame`.
- Experiment 2 is self-referenced here (medoid and floor of each run's own still recording), unlike
  `derive_exp2_home.py` / `derive_method_comparison.py`, which use the other run's motion-phase medoid.
- The whole-record gate of run 144756 reproduces the Figure 5 numbers; the energy-weighted sum of
  the four tiling gates equals the whole-record distance (stored as `tiling_err`).
- Importing `onset_vpets` also imports `raw_l2_trace` and `resp_vpets_study`, which only define
  constants at import; none of their hard-coded paths is used.
