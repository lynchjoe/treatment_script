# CLAUDE.md

Orientation for `treatment_script`: what this directory is, the hardware and data
rules that are not negotiable, and the house style. Read this before writing or
running anything here.

---

## 1. What this directory is

Histotripsy treatment experiments. One subdirectory per experiment, each holding
the script that was run and the data it produced. The scripts drive a real
ultrasound array over real tissue: running one is a physical event, not a
computation, and it cannot be undone or repeated identically.

| Directory | Experiment |
|---|---|
| `liver_dose_2026/` | Dose-response in ex vivo cow liver. The current work. |
| `ellen_kidney_8Sept2026/` | Ex vivo cow kidney, MRE project. Most recent completed run. |
| `pig_28May2026/` | In vivo pig, with respiratory gating and a spring-model dose estimate. |
| `steering_partitions/` | Scratch; effectively empty. |
| `visualize_wfs.py` | Top-level viewer for saved waveforms; wraps `wfs_window` from the `mechanisticModel` repo. |

**This is not a library, and it is not being built into one.** The scripts are the
deliverable. They are written per experiment and they repeat each other on
purpose — the copy that ran is the record of what ran. Do not refactor across
experiment directories, do not hoist shared helpers to the top level, and do not
propose a package layout. Joel sets up the high-level structure of a script; the
work here is filling in and fixing specific functions when asked.

Never edit a script in a *completed* experiment's directory. It documents a
treatment that already happened.

---

## 2. Hardware rules

These are the rules that exist because the failure modes are physical. They are
not style preferences and they do not have exceptions.

### 2.1 The high-voltage power supply: ask first, every time

**Get Joel's explicit permission before any power-supply call**, including the
connect. In a standard script that is all four of these:

```python
t.connectToPowerSupply()        # <-- already requires permission
t.setPowerSupplyVoltage(60)
t.setPowerSupplyCurrent(5)
t.enablePowerSupplyOutput()
```

Permission is per session and per run. A yes for one script does not carry to the
next one, to a rerun after an edit, or to "just checking it still connects."

### 2.2 Connecting to the array for debugging is fine

No permission needed to `connectToFpgas()`, `setActiveTransducers()`,
`uploadSteeringLocs()`, or to read board state. With the supply off, the array
cannot transmit. This is the normal way to debug a command tree, a steering
upload, or a data-acquisition setup, and it is the preferred way — verify
everything that can be verified cold before anyone asks about the supply.

### 2.3 Which array is physically connected varies

The ICH and liver arrays share a bench **and the same board IPs** (board N is at
`192.168.1.(100+N)` for either). There is no default to assume and nothing in a
script that records which one answered. Ask Joel which array is on the bench
before interpreting any measurement, and before trusting an element count or a
geometry lookup. Array topology lives in
`sukesChip/histotripsy/config_file_gen/array_conf_files/<name>Config.csv`.

---

## 3. Data

**Never delete a data file. Ever, without asking first.** That means `.h5`,
`.npy`, and `.npz` anywhere in this tree, and in practice everything under a
`save_data/` directory.

The reason is not disk cost. Every one of these files is the only record of one
treatment, on one piece of tissue, in a state that no longer exists. A rerun
produces a *different* measurement, not the same one again. There is no
regenerating them and no undo.

This extends to anything that destroys a file without the word "delete" in it:
overwriting, truncating, `savefig` onto an existing name, moving a directory out
from under a path something else writes to, `git clean`, or a checkout that would
discard one. Ask first in all of those cases.

Layout: `<experiment>/save_data/<ddmmmyy>/`, holding one `.h5` per bulk write
named from the treatment metadata (`MRE_test02_loc_02_0.h5`), plus the steering
locations that produced it (`..._locs.npy`) and any derived tables (`.csv`). The
tree is ~219 GB as of September 2026 and is not backed up by this repository.

---

## 4. The sukesChip repository

Everything that actually talks to the array lives in `/Users/joel/research/sukesChip`
— the `Transducer` API, the backend sockets, the C board client, the steering
geometry, the HDF5 saving. Nothing here runs without it, so **every session
working in this directory needs to know it is there.**

**It is read-only from here.** Read it freely to understand an API or to work out
why something behaves the way it does. Do not edit it, do not commit to it. A bug
found in it gets reported to Joel, not patched.

`sukesChip/CLAUDE.md` is long, specific, and worth reading — it is where the
hardware failure modes that have cost real time are written down. Section 3 in
particular ("Pitfalls") covers things that fail silently rather than raising.

### The API has moved since the older scripts here

`pig_28May2026/` predates a reorganization and **will not import** against the
current sukesChip. Treat those files as a record of what ran in May 2026, not as
a template:

| Old (won't import) | Current |
|---|---|
| `from histotripsy.utils.steeringGenerators import HCP` | `from histotripsy.utils.geometry.steering import HCP` |
| `from histotripsy.server import arrayServer` → `arrayServer.Transducer(...)` | `from histotripsy.server import Transducer` |

`liver_dose_2026/script.py` and `ellen_kidney_8Sept2026/script.py` are on the
current API. Copy from those.

---

## 5. Running things

Use **`/usr/local/bin/python3.12`**. It has `histotripsy`, `matplotlib`, `h5py`,
and PyQt5. The bare `python3` on `PATH` has none of them and fails at the first
import, which looks like a broken script rather than a wrong interpreter.

```bash
/usr/local/bin/python3.12 liver_dose_2026/script.py
```

`.vscode/settings.json` points the IDE at the framework build
(`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`) instead. It
carries the same packages; the two are interchangeable in practice, but when
reproducing something from a shell use the one above.

**`VPETS_motion_comp/` is the exception: use `~/.venvs/vpets_in_vitro/bin/python`** (Python
3.14). It has `histotripsy`, `armctl`, `h5py`, `matplotlib`, PySide6 and pytest. The 3.12
interpreter above has no `armctl`, so `common/arm_io.py` fails at import there. Its tests:

```bash
cd VPETS_motion_comp && ~/.venvs/vpets_in_vitro/bin/python -m pytest tests -q -n 6 --dist loadgroup          # quick set, ~1.5 min
cd VPETS_motion_comp && ~/.venvs/vpets_in_vitro/bin/python -m pytest tests -q -n 6 --dist loadgroup --full   # everything
```

`-n 6 --dist loadgroup` is pytest-xdist: six worker processes, and tests marked with the same
`xdist_group` stay on one worker. Without those flags (or on a machine without xdist, like the
Linux GE machine) the same command runs serially and takes about four times as long.
`--full` adds the few long simulated runs listed in `FULL_TESTS` in `tests/conftest.py`; each
one's behaviour is also checked by a quick test.

The suite simulates the arm and the treatment loop on a clock, so its wall time is set by
`VPETS_TEST_CLOCK` (`tests/conftest.py`): unset, the clock runs 3x faster than real time
serially and 2x under xdist (six workers slow the CPU-bound synthetic frames, and 3x then trips
treat.py's frame-gap stop); `=1` is real time and takes about 15 minutes. Leave it unset on this
Mac. `=1` is only for a slow or emulated machine (the amd64 Docker container), where the faster
clock makes timing tests flake. Don't raise `-n` above 6: at 8 the timing tests fail. Run the
affected test files while working, the quick set often, and `--full` once before a commit.

Never run a treatment script to "see if it works." `__main__` in these files
connects to the array, brings up the supply, and fires. Test a function by
importing the module and calling that function.

---

## 6. Version control

A local git repository, no remote. It tracks the Python scripts, the notebook,
and this file. All data files are gitignored (see `.gitignore`) — deliberately,
so that no history rewrite can ever take a treatment record with it.

Commit script changes as they are made, so a given run can be traced to the code
that produced it. Data never enters a commit, not even a small `.npy`.

---

## 7. House style

Follow `/Users/joel/research/receiveProcessing/CLAUDE.md` §3 for **docstrings and
comments**. Its "heavy imports are deferred" rule does *not* apply here — these
are scripts, and a top-level `import matplotlib.pyplot as plt` is correct.

The short version of what carries over:

- **Function docstrings are a description plus an input/output block.** The
  description caps at about four lines. The block uses `:param:` / `:type:` /
  `:returns:` / `:rtype:`, and `:type:` carries what the annotation cannot —
  units, shape, dtype, what `None` means.
- **Every function annotates its parameters and its return type.**
- **Module and function docstrings are session-independent.** Never reference a
  prompt, a conversation, or who asked for something. Someone reading the file in
  two years should need nothing but the file.
- **Durable rationale goes in the docstring, not in a comment.** A numerical
  guard, a hardware quirk, an alternative that was tried and rejected — that is
  the most valuable text in the file and it belongs where it can be found.
- **Comments inside a function are one line, two at most**, and describe the step
  the code is about to take.
- **Units are part of the name**, and array assignments carry a trailing shape
  comment: `wfs = ...  # (n_pls, n_ele, n_sample)`.

Local to this directory, on top of that:

- **Treatment parameters are `ALL_CAPS` constants with an aligned trailing unit
  comment**, declared at the top of the function that fires, or at module scope
  when something else has to agree with them:

  ```python
  P_TREAT     = 50                            # MPa
  PRF_TREAT   = 300                           # Hz
  VOLUME      = np.array([10.0, 10.0, 10.0])  # mm, prescribed treatment volume
  ```

  Grouped by what they configure, blank line between groups. Keep the alignment.

- **A physical quantity is never a bare literal at its point of use.** A `50` in
  a `fireAt` call is unreviewable; `P_TREAT` with `# MPa` above it is.

- **Absolute paths are fine here** and receiveProcessing's rule against them does
  not apply. `saveDir` is an absolute path on purpose — it is part of what the
  experiment declares. Check it character by character when a script is copied: a
  typo'd directory does not raise, it silently creates the wrong one and scatters
  the run across two places.

- **Plotting functions return the figure and do not call `plt.show()`.** Showing
  is the caller's decision, and a function that shows cannot save.

---

## 8. Pitfalls found here

**`Axes3D.set_box_aspect()` renormalizes an ndarray argument in place.** Passing a
module-level constant to it rewrites that constant — `VOLUME` went from
`[15, 15, 15]` to `[1.10, 1.10, 1.10]`, so the plot was right and the *next*
treatment would have been a 1.1 mm cube. Pass a tuple, or a copy. Assume the same
of any matplotlib call taking an aspect, extent, or limits array.

**The steering generators do not mutate their arguments** — checked directly on
`HCP().genPts()`, which leaves `steering_dims`, `origin`, and `bubble_radii`
untouched. They are safe to hand module constants.

**`genPts` clips to the prescribed volume rather than filling it exactly.** The
lattice pitch does not divide the box evenly, so a 15 mm prescription with a
1.5 × 1.0 × 1.0 mm pitch returns points spanning about ±7.47 mm, not ±7.5. This is
deliberate in sukesChip (the block is centered on its own extent, losing a partial
outer layer, so that the cloud is actually centered on the origin). Do not "fix"
the discrepancy.
