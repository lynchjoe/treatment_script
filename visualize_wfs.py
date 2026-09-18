#!/usr/bin/env python3.12
"""
visualize_wfs.py -- interactive viewer for this treatment's saved waveforms.

Thin wrapper: the window itself is `visualize.wfs_window` over in the
mechanisticModel repo, and nothing is copied from it. All this module does
is turn one bulk-save HDF5 written by `histotripsy` into the `WaveformSet`
that window already knows how to display.

Bulk saves land in `save_data/`, one per bulk write, named from the
treatment metadata (`test1_loc_02_0.h5`), each holding

    wfs               (n_pulses, n_elements, n_samples)  raw ADC counts
    acq_timestamps    (n_pulses, n_elements)
    sf_mhz, reclens   same shape, per pulse and element
    array_coords      (n_elements, 3), good_rcv_ele_mask (n_elements,)
    <attrs>           patient_id, treatment_id, loc_id, array_id,
                      executed_cmd, script_source, written_utc, ...

Everything but `wfs` lands in `WaveformSet.meta` (attrs under "attrs"),
per-pulse arrays trimmed to the same pulse range as the waveforms.

One file per window, loaded once -- rerun to pick up later saves.

Running it
----------
Edit the `main(...)` call at the bottom and hit Run. `source` takes any of
the selectors in this module, passed either bare or called:

    main(newest)                     # newest .h5 in save_data/
    main(oldest)                     # first save of the run
    main(named("test1_loc_02_0"))    # by name, with or without .h5
    main(named("save_data/x.h5"))    # or by any path
    main(newest, pulses=(0, 50), mode=WAVEFIELD)

`list_saves()` prints what's in `save_data/` without opening anything.

The IDE's interpreter has to be the framework python3.12 -- PyQt5 and h5py
are installed there, not in `/opt/homebrew/bin/python3`.

Keybinds, mouse and view modes are whatever `wfs_window` provides; as of
writing:

  a / d, left / right : prev / next pulse       t : traces <-> wavefield
  shift + a / d       : jump 10 pulses          c : cycle colormap
  home / end          : first / last pulse      f : fit color limits
  [ / ]               : trace gain              r : reset scaling
  scroll              : step pulses           esc : close

From a notebook, `launch(...)` takes the same arguments as `main` but
spawns the viewer as a separate process, keeping the Qt event loop out of
the kernel. Importing this module pulls in no Qt: the viewer's own
lazy-import discipline is preserved here.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SAVE_DIR = HERE / "liver_dose_2026/save_data/"

# where the shared viewer lives; overridable when the repos aren't siblings
MECH_MODEL_ROOT = Path(
    os.environ.get("MECHANISTIC_MODEL_ROOT", HERE.parents[0] / "mechanisticModel")
)

TRACES = "traces"
WAVEFIELD = "wavefield"

# what `c` cycles through in the window, listed here only so a `cmap=`
# argument can be written without going and reading wfs_window
CMAPS = ["RdBu_r", "seismic", "gray", "viridis", "magma"]


def _add_mech_model_to_path(root=None):
    """
    Put the mechanisticModel repo on sys.path so `visualize` imports.

    Appended rather than inserted: this file is `visualize_wfs.py` too, and
    the copy sitting next to the treatment script is the one that should win
    for a bare script run.
    """
    root = Path(root or MECH_MODEL_ROOT).expanduser().resolve()
    if not (root / "visualize" / "wfs_window.py").exists():
        raise SystemExit(
            f"can't find the shared viewer under {root}\n"
            f"  expected {root / 'visualize' / 'wfs_window.py'}\n"
            f"  pass repo=... to main(), or set MECHANISTIC_MODEL_ROOT, to "
            f"point at the mechanisticModel checkout")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root


# ── picking a save ────────────────────────────────────────────────────────────
def find_saves(save_dir=SAVE_DIR):
    """Every bulk-save .h5 under `save_data/`, oldest write first."""
    return sorted(Path(save_dir).rglob("*.h5"), key=lambda p: p.stat().st_mtime)


def list_saves(save_dir=SAVE_DIR):
    """Print the bulk saves and their sizes; returns the paths."""
    saves = find_saves(save_dir)
    if not saves:
        print(f"no .h5 files under {save_dir}")
    for p in saves:
        print(f"{p.name}\t{p.stat().st_size / 1e6:7.1f} MB")
    return saves


def newest(save_dir=SAVE_DIR):
    """Most recently written save -- the usual thing to look at."""
    saves = find_saves(save_dir)
    if not saves:
        raise SystemExit(f"no .h5 files under {save_dir}")
    return saves[-1]


def oldest(save_dir=SAVE_DIR):
    """First save of the run."""
    saves = find_saves(save_dir)
    if not saves:
        raise SystemExit(f"no .h5 files under {save_dir}")
    return saves[0]


def named(name, save_dir=SAVE_DIR):
    """
    One save by name or path.

    Takes a full path, a path relative to the treatment directory, or a
    bare file name with or without the extension ("test1_loc_02_0").
    """
    for cand in (Path(name), HERE / str(name),
                 Path(save_dir) / str(name), Path(save_dir) / f"{name}.h5"):
        if cand.is_file():
            return cand.resolve()
    raise SystemExit(f"no such bulk save: {name} (looked in {save_dir})")


def _resolve_source(source, save_dir=SAVE_DIR):
    """
    Whatever `source` names, as something `load_treatment_h5` can open.

    A selector may be handed over bare (`main(newest)`) or already called
    (`main(newest())`, `main(named("test1_loc_02_0"))`), and a path or an
    already-loaded WaveformSet both pass straight through -- so the run
    block at the bottom reads the same either way.
    """
    if callable(source):
        return source(save_dir)
    if source is None:
        return newest(save_dir)
    return source


# ── loading ───────────────────────────────────────────────────────────────────
def _samp_freq_mhz(f, override=None):
    """
    Sampling rate in MHz for a bulk save, or None if the file doesn't say.

    The writer stores a rate per (pulse, element) in `sf_mhz` when it can,
    but that dataset is missing from files whose metadata pass fell over,
    so the attrs are checked too. Rates are recorded in MHz -- anything
    large enough to be Hz (the acquisition asks for 5e6) is converted, so a
    file written either way reads back the same.
    """
    if override is not None:
        return float(override)

    raw = None
    for key in ("sf_mhz", "samp_freq", "sampling_freq", "samp_freq_mhz"):
        if key in f:
            raw = np.asarray(f[key][...], dtype=np.float64)
            break
        if key in f.attrs:
            raw = np.asarray(f.attrs[key], dtype=np.float64)
            break
    if raw is None:
        return None

    # per-pulse rates, and idle channels read back as zero; the median of
    # what actually recorded is the rate the acquisition ran at
    good = raw[np.isfinite(raw) & (raw > 0)]
    if good.size == 0:
        return None

    fs = float(np.median(good))
    return fs / 1e6 if fs > 1e3 else fs


def load_treatment_h5(path, pulses=None, samp_freq=None):
    """
    One bulk save as a `WaveformSet` -- the container the viewer takes.

    Only the requested pulse range is read off disk; a 30-pulse-per-location
    volume treatment still writes files big enough that reading all of one
    to look at ten pulses is a waste.
    """
    import h5py

    from load_data import WaveformSet

    path = Path(path)
    with h5py.File(path, "r") as f:
        if "wfs" not in f:
            raise SystemExit(f"{path} has no 'wfs' dataset "
                             f"(found: {', '.join(f.keys()) or 'nothing'})")

        dset = f["wfs"]
        start, stop = _resolve_pulses(pulses, dset.shape[0])
        wfs = dset[start:stop]

        fs = _samp_freq_mhz(f, samp_freq)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v)
                 for k, v in f.attrs.items()}

        n_pls_file = dset.shape[0]
        meta = {"attrs": attrs}
        for key, other in f.items():
            if key == "wfs" or not isinstance(other, h5py.Dataset):
                continue
            # per-pulse arrays (acq_timestamps, sf_mhz, reclens) are stored
            # pulses-first, so they get the same trim as the waveforms;
            # per-element ones (array_coords, the element mask) come whole
            per_pulse = other.ndim and other.shape[0] == n_pls_file
            meta[key] = other[start:stop] if per_pulse else other[...]

    return WaveformSet(wfs=wfs, samp_freq=fs, source=path, loc_id=path.stem,
                       array=str(attrs.get("array_id", "")), pls_offset=start,
                       meta=meta)


def _resolve_pulses(pulses, n_available):
    """Normalize a (start, stop) / slice / None pulse selection."""
    if pulses is None:
        return 0, n_available
    start, stop = ((pulses.start, pulses.stop) if isinstance(pulses, slice)
                   else pulses)
    start = 0 if start is None else max(0, int(start))
    stop = n_available if stop is None else min(n_available, int(stop))
    if stop <= start:
        raise SystemExit(f"empty pulse range [{start}:{stop}) of {n_available}")
    return start, stop


# ── entry points ──────────────────────────────────────────────────────────────
def main(source=newest, pulses=None, samp_freq=None, mode=TRACES,
         cmap=CMAPS[0], repo=None, save_dir=SAVE_DIR):
    """
    Open the viewer in *this* process and block until the window closes.

    Parameters
    ----------
    source : callable, path or WaveformSet
        Which save to open: a selector from this module (`newest`,
        `oldest`, `named("test1_loc_02_0")`), a path, or a loaded set.
    pulses : (start, stop) or None
        Pulse range to read; None loads them all.
    samp_freq : float or None
        Sampling rate in MHz, overriding whatever the file records. None
        reads it from the file, falling back to a sample-index x axis.
    mode : TRACES or WAVEFIELD
        Initial view; `t` toggles it in the window either way.
    cmap : str
        Initial wavefield colormap, one of CMAPS.
    repo : path or None
        mechanisticModel checkout holding the viewer.

    From a notebook use `launch` instead -- a Qt event loop inside the
    kernel blocks the kernel for as long as the window is open.
    """
    _add_mech_model_to_path(repo)

    from load_data import WaveformSet

    source = _resolve_source(source, save_dir)
    ws = (source if isinstance(source, WaveformSet)
          else load_treatment_h5(source, pulses=pulses, samp_freq=samp_freq))

    print(f"[visualize_wfs] {ws.source}\n[visualize_wfs] {ws!r}")
    if ws.samp_freq is None:
        print("[visualize_wfs] no sampling rate in the file; x axis is sample "
              "index (pass samp_freq=5 for the 5 MHz acquisition)")

    # imported here, not at module scope: `wfs_window` switches matplotlib to
    # the Qt5Agg backend, which would hijack inline plotting in a notebook
    # kernel that only wanted `launch`
    from visualize import wfs_window

    return wfs_window.run(ws, mode=mode, cmap=cmap)


def launch(source=newest, pulses=None, samp_freq=None, mode=TRACES,
           cmap=CMAPS[0], repo=None, save_dir=SAVE_DIR,
           python=None, check_seconds=3.0):
    """
    Spawn the viewer as a separate process and return the Popen handle.

    Same arguments as `main`, plus the interpreter to run it under. This is
    the notebook entry point: the Qt event loop lives in the child, so the
    kernel stays free and several saves can be open at once. Call
    `.terminate()` on the handle to close that window from the parent.

    The child resolves `source` itself, so a selector can be passed here by
    name the same as to `main` -- anything else is sent across as a path.

    A window that never appears is almost always Qt missing from that
    interpreter -- homebrew's python3 has no PyQt5 -- so the child's output
    is watched for `check_seconds` and reported here rather than lost to a
    detached process.
    """
    # selectors are named again in the child rather than resolved here, so a
    # `launch(newest)` still picks the newest file at the moment it opens
    src = (f"v.{source.__name__}" if callable(source)
           and getattr(source, "__module__", None) == __name__
           else repr(str(_resolve_source(source, save_dir))))

    call = (f"import sys; sys.path.insert(0, {str(HERE)!r}); "
            f"import visualize_wfs as v; "
            f"v.main({src}, pulses={pulses!r}, samp_freq={samp_freq!r}, "
            f"mode={mode!r}, cmap={cmap!r}, repo={None if repo is None else str(repo)!r}, "
            f"save_dir={str(save_dir)!r})")

    proc = subprocess.Popen([python or sys.executable, "-c", call],
                            stderr=subprocess.PIPE)

    deadline = time.monotonic() + check_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode(errors="replace").strip()
            print(f"[visualize_wfs] viewer exited immediately "
                  f"(rc={proc.returncode})")
            if err:
                print(err)
            print(f"[visualize_wfs] interpreter was: {python or sys.executable}\n"
                  f"                if Qt can't start there, pass another one, "
                  f"e.g. launch(..., python='python3.12')")
            return proc
        time.sleep(0.1)
    return proc


# ── run me ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # list_saves()

    main(
        named("liver_dose_PPL_15_test_loc_02_1"),                 # newest, oldest, or named("test1_loc_02_0")
        pulses      = (0,100),     # (start, stop), or None for all of them
        samp_freq   = None,     # MHz; None reads it out of the file
        mode        = WAVEFIELD,   # TRACES or WAVEFIELD
        cmap        = "viridis", # wavefield colormap; see CMAPS
    )
