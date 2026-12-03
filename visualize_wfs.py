#!/usr/bin/env python3.12
"""
visualize_wfs.py -- interactive viewer for this treatment's saved waveforms.

Thin wrapper over `rcvproc.visualize.interactive`, in the receiveProcessing
repo. Nothing is copied from it, and nothing here reads a data file: rcvproc
loads the bulk-save HDF5 the array's saver writes -- its "flat" layout, one
location per file -- and resolves the sampling rate, the recording array and
the per-pulse metadata itself. All this module adds is a way to say *which*
save to open without typing a path.

Bulk saves land in `SAVE_DIR`, one per bulk write, named from the treatment
metadata (`MRE_test03_loc_01_0.h5`), each holding

    wfs               (n_pulses, n_elements, n_samples)  raw ADC counts
    acq_timestamps    (n_pulses, n_elements)
    sf_mhz, reclens   same shape, per pulse and element
    array_coords      (n_elements, 3), good_rcv_ele_mask (n_elements,)
    <attrs>           patient_id, treatment_id, loc_id, array_id,
                      executed_cmd, script_source, written_utc, ...

Everything but `wfs` lands in `Acquisition.meta`, with per-pulse arrays
trimmed to the same pulse range as the waveforms.

Running it
----------
Edit the `main(...)` call at the bottom and hit Run. `source` takes any of the
selectors in this module, passed either bare or already called:

    main(newest)                          # newest .h5 in SAVE_DIR
    main(oldest)                          # first save of the run
    main(named("MRE_test03_loc_01_0"))    # by name, with or without .h5
    main(named("/Volumes/T9/x.h5"))       # or by any path
    main(newest, pulses=(0, 50), mode=WAVEFIELD)

`list_saves()` prints what is in `SAVE_DIR` without opening anything.

Anything rcvproc's viewer accepts and this module does not name -- `array_id`,
`sweep`, `n_pulse`, `bubbles` -- is forwarded through `**kwargs`.

Marking the collapse the damage fit uses
----------------------------------------
`collapse_window_samples=(start, stop)` marks, on every displayed pulse, the
coherence-factor peak the damage fit takes as that pulse's collapse: the single
strongest `cf_detect` peak in that sample window, found by rcvproc itself
rather than re-derived here. It is drawn by the viewer's own collapse marker
(the dashed vertical line its `bubbles` overlay draws), so it looks the same as
any other detected collapse. Nucleation is not marked: the fit holds it at a
fixed sample rather than detecting it.

Detection runs only on the pulses loaded for display, so the marker's pulse
index is the displayed pulse's, whatever `pulses` slices out of the file. A
file recorded as sweeps is refused, because the viewer drops the overlay the
moment its sweep chooser reloads.

The same window is also handed to the viewer as `cf_window_samples`, which is
where its "CF collapse" box (key k) searches: checked, it marks the displayed
pulse's CF pick with a solid line, found on demand, and with "minus previous"
also checked it is found on the pulse minus the one before it. With
`collapse_window_samples=None` the box searches the whole record, or the
window given as `cf_window_samples=`; that route needs no pre-computed markers,
so it also works on a sweeps file.

The interpreter has to be one carrying PyQt5: the framework python3.12 or
/usr/local/bin/python3.12, never /opt/homebrew/bin/python3.

Controls are whatever the rcvproc window provides. It carries its own
on-screen sliders and choosers, so read
`rcvproc/visualize/interactive/wfs_window.py` rather than a list here, which
would drift from it silently.

From a notebook use `launch(...)`, which takes the same arguments and runs the
viewer in a separate process, keeping the Qt event loop out of the kernel.
Importing this module pulls in neither matplotlib nor Qt: rcvproc defers both
until a window actually opens.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from rcvproc.core import Acquisition, BubbleEvent, BubbleSet, EventRecord
from rcvproc.detect import cf_detect
from rcvproc.load_data import list_sweeps, load
from rcvproc.visualize.interactive import MODE_TRACES, MODE_WAVEFIELD
from rcvproc.visualize.interactive import STYLE_CMAPS as CMAPS
from rcvproc.visualize.interactive import launch as _rcv_launch
from rcvproc.visualize.interactive import view as _rcv_view

SAVE_DIR = Path("/Users/joel/research/treatment_script/liver_dose_2026/save_data")

TRACES = MODE_TRACES
WAVEFIELD = MODE_WAVEFIELD

LAUNCH_CHECK_SECONDS = 3.0      # s, how long `launch` watches a marked child for an immediate exit

# viewer kwargs that describe what to show rather than how to read the file
_VIEW_ONLY_KWARGS = ("sweep", "n_pulse", "bubbles", "cf_window_samples")


# ── picking a save ────────────────────────────────────────────────────────────
def find_saves(save_dir: str | Path = SAVE_DIR) -> list[Path]:
    """Every bulk-save .h5 under `save_dir`, oldest write first.

    :param save_dir: directory the run is writing its bulk saves into
    :type save_dir: str | Path

    :returns: the saves, sorted by modification time
    :rtype: list[Path]
    """
    return sorted(Path(save_dir).rglob("*.h5"), key=lambda p: p.stat().st_mtime)


def list_saves(save_dir: str | Path = SAVE_DIR) -> list[Path]:
    """Print the bulk saves and their sizes, opening nothing.

    :param save_dir: directory the run is writing its bulk saves into
    :type save_dir: str | Path

    :returns: the same paths `find_saves` would return
    :rtype: list[Path]
    """
    saves = find_saves(save_dir)
    if not saves:
        print(f"no .h5 files under {save_dir}")
    for p in saves:
        print(f"{p.name}\t{p.stat().st_size / 1e6:7.1f} MB")
    return saves


def newest(save_dir: str | Path = SAVE_DIR) -> Path:
    """Most recently written save -- the usual thing to look at.

    :param save_dir: directory the run is writing its bulk saves into
    :type save_dir: str | Path

    :returns: path to the newest bulk save
    :rtype: Path
    """
    saves = find_saves(save_dir)
    if not saves:
        raise SystemExit(f"no .h5 files under {save_dir}")
    return saves[-1]


def oldest(save_dir: str | Path = SAVE_DIR) -> Path:
    """First save of the run.

    :param save_dir: directory the run is writing its bulk saves into
    :type save_dir: str | Path

    :returns: path to the oldest bulk save
    :rtype: Path
    """
    saves = find_saves(save_dir)
    if not saves:
        raise SystemExit(f"no .h5 files under {save_dir}")
    return saves[0]


def named(name: str | Path, save_dir: str | Path = SAVE_DIR) -> Path:
    """One save by name or path.

    Takes a full path, a path relative to the working directory, or a bare
    file name with or without the extension ("MRE_test03_loc_01_0").

    :param name: what to look for, as a path or a bare save name
    :type name: str | Path

    :param save_dir: directory the run is writing its bulk saves into
    :type save_dir: str | Path

    :returns: the resolved path to that bulk save
    :rtype: Path
    """
    for cand in (Path(name), Path(save_dir) / str(name),
                 Path(save_dir) / f"{name}.h5"):
        if cand.is_file():
            return cand.resolve()
    raise SystemExit(f"no such bulk save: {name} (looked in {save_dir})")


def _resolve_source(source: Any, save_dir: str | Path = SAVE_DIR) -> Any:
    """Whatever `source` names, as something rcvproc's viewer can open.

    A selector may be handed over bare (`main(newest)`) or already called
    (`main(newest())`, `main(named("MRE_test03_loc_01_0"))`), and a path or an
    already-loaded Acquisition both pass straight through -- so the run block
    at the bottom reads the same either way.

    :param source: selector, path, or a loaded Acquisition; None means newest
    :type source: callable, str, Path, Acquisition or None

    :param save_dir: directory a selector should search
    :type save_dir: str | Path

    :returns: a path or an Acquisition, never a selector
    :rtype: Path | Acquisition
    """
    if callable(source):
        return source(save_dir)
    if source is None:
        return newest(save_dir)
    return source


# ── collapse marker ───────────────────────────────────────────────────────────
def collapse_markers(acq: Acquisition, window_samples: tuple[int, int]) -> BubbleSet:
    """Each pulse's CF collapse peak, as the damage fit picks it, for the overlay.

    The viewer's overlay draws a BubbleSet, so each collapse is paired with a
    negative nucleation record (`is_negative=True`, no sample): the overlay
    skips a record with no sample, leaving only the collapse line.

    :param acq: the acquisition being displayed, already sliced to its pulses
    :type acq: Acquisition

    :param window_samples: (start, stop) collapse search window, sample
        indices into each pulse's trace
    :type window_samples: tuple[int, int]

    :returns: one pairing per pulse, pls_idx relative to `acq.wfs[0]`
    :rtype: BubbleSet
    """
    col = cf_detect(acq, event_type="collapse", window_samples=window_samples,
                    max_events_per_pulse=1)
    bubbles = [BubbleEvent(
                   nucleation=EventRecord("nucleation", rec.pls_idx,
                                          loc_id=rec.loc_id, is_negative=True),
                   collapse=rec, pls_idx=rec.pls_idx, loc_id=rec.loc_id)
               for rec in col.positives()]
    return BubbleSet(bubbles=bubbles, provenance=col.provenance,
                     loc_id=col.loc_id, array_id=col.array_id,
                     pls_offset=int(acq.pls_offset))


def _load_marked(target: Any, pulses: tuple[int | None, int | None] | None,
                 samp_freq_mhz: float | None, window_samples: tuple[int, int],
                 view_kwargs: dict[str, Any]) -> tuple[Acquisition, BubbleSet]:
    """Load the pulses to be displayed once, and find their collapse markers.

    The Acquisition is handed to the viewer in place of the path, which shows
    it as-is, so the markers are computed on exactly the pulses on screen.

    :param target: path or loaded Acquisition, as `_resolve_source` returns
    :type target: Path | str | Acquisition

    :param pulses: (start, stop) pulse range; None loads every pulse
    :type pulses: tuple[int | None, int | None] | None

    :param samp_freq_mhz: sampling rate in MHz overriding the file's; None reads it
    :type samp_freq_mhz: float | None

    :param window_samples: (start, stop) collapse search window in samples
    :type window_samples: tuple[int, int]

    :param view_kwargs: the extra kwargs bound for rcvproc's `view`
    :type view_kwargs: dict[str, Any]

    :returns: the loaded acquisition and its markers
    :rtype: tuple[Acquisition, BubbleSet]
    """
    if view_kwargs.get("bubbles") is not None:
        raise ValueError("pass either bubbles or collapse_window_samples, not both")
    if not isinstance(target, Acquisition) and list_sweeps(target):
        raise ValueError(f"{target} is a sweeps file; the viewer drops the "
                         "collapse markers when it reloads a sweep")

    loader_kwargs = {k: v for k, v in view_kwargs.items() if k not in _VIEW_ONLY_KWARGS}
    acq = load(target, pulses=pulses, samp_freq_mhz=samp_freq_mhz, **loader_kwargs)
    return acq, collapse_markers(acq, window_samples)


# ── entry points ──────────────────────────────────────────────────────────────
def main(source: Any = newest, pulses: tuple[int | None, int | None] | None = None,
         samp_freq_mhz: float | None = None, mode: str = TRACES,
         cmap: str | None = None,
         collapse_window_samples: tuple[int, int] | None = None,
         save_dir: str | Path = SAVE_DIR, **kwargs: Any) -> Any:
    """Open the viewer in *this* process and block until the window closes.

    From a notebook use `launch` instead -- a Qt event loop inside the kernel
    blocks the kernel for as long as the window is open.

    :param source: which save to open: a selector from this module (`newest`,
        `oldest`, `named(...)`), a path, or a loaded Acquisition
    :type source: callable, str, Path, Acquisition or None

    :param pulses: (start, stop) pulse range; None loads every pulse
    :type pulses: tuple[int | None, int | None] | None

    :param samp_freq_mhz: sampling rate in MHz, overriding what the file
        records. None reads it from the file, falling back to a sample-index
        x axis when the file does not say
    :type samp_freq_mhz: float | None

    :param mode: initial view, TRACES or WAVEFIELD
    :type mode: str

    :param cmap: initial wavefield colormap, one of CMAPS; None takes
        rcvproc's own default
    :type cmap: str | None

    :param collapse_window_samples: (start, stop) sample window in which to
        mark each pulse's CF collapse peak; see `collapse_markers`. Also
        where the viewer's "CF collapse" box searches. None draws no marker
        and leaves that box searching the whole record. Refused for a sweeps file
    :type collapse_window_samples: tuple[int, int] | None

    :param save_dir: directory a bare selector should search
    :type save_dir: str | Path

    :param kwargs: forwarded to `rcvproc`'s viewer -- `array_id`, `sweep`,
        `n_pulse`, `bubbles`, `cf_window_samples`
    :type kwargs: Any

    :returns: whatever rcvproc's `view` returns when the window closes
    :rtype: Any
    """
    target = _resolve_source(source, save_dir)
    if collapse_window_samples is not None:
        target, kwargs["bubbles"] = _load_marked(
            target, pulses, samp_freq_mhz, collapse_window_samples, kwargs)
        # the viewer's CF collapse box searches the window the markers came from
        kwargs.setdefault("cf_window_samples", collapse_window_samples)
    return _rcv_view(target, pulses=pulses, samp_freq_mhz=samp_freq_mhz,
                     mode=mode, cmap=cmap, **kwargs)


def launch(source: Any = newest, pulses: tuple[int | None, int | None] | None = None,
           samp_freq_mhz: float | None = None, mode: str = TRACES,
           cmap: str | None = None,
           collapse_window_samples: tuple[int, int] | None = None,
           save_dir: str | Path = SAVE_DIR, python: str | None = None,
           **kwargs: Any) -> subprocess.Popen:
    """Spawn the viewer as a separate process and return the process handle.

    Same arguments as `main`, plus the interpreter to run it under. This is
    the notebook entry point: the Qt event loop lives in the child, so the
    kernel stays free and several saves can be open at once. Call
    `.terminate()` on the handle to close that window from the parent.

    A selector is resolved *here*, not in the child, because the child is
    given a path on its command line. `launch(newest)` therefore opens the
    newest save as of this call rather than as of the window appearing.

    rcvproc's launcher cannot carry the collapse markers, so with
    `collapse_window_samples` set the child instead runs this module's `main`
    and finds them itself; the arguments then reach it as Python literals.

    :param source: which save to open; an Acquisition cannot be passed, as the
        child receives a command line rather than a live object
    :type source: callable, str, Path or None

    :param pulses: (start, stop) pulse range; None loads every pulse
    :type pulses: tuple[int | None, int | None] | None

    :param samp_freq_mhz: sampling rate in MHz, overriding what the file records
    :type samp_freq_mhz: float | None

    :param mode: initial view, TRACES or WAVEFIELD
    :type mode: str

    :param cmap: initial wavefield colormap, one of CMAPS; None takes
        rcvproc's own default
    :type cmap: str | None

    :param collapse_window_samples: (start, stop) sample window in which to
        mark each pulse's CF collapse peak; None draws no marker
    :type collapse_window_samples: tuple[int, int] | None

    :param save_dir: directory a bare selector should search
    :type save_dir: str | Path

    :param python: interpreter to run the child under; None reuses this one.
        A window that never appears is almost always Qt missing there
    :type python: str | None

    :param kwargs: forwarded to `rcvproc`'s launcher -- `array_id`, `sweep`,
        `n_pulse`, `check_seconds`
    :type kwargs: Any

    :returns: handle on the viewer process
    :rtype: subprocess.Popen
    """
    target = _resolve_source(source, save_dir)
    if collapse_window_samples is None:
        return _rcv_launch(target, pulses=pulses, samp_freq_mhz=samp_freq_mhz,
                           mode=mode, cmap=cmap, python=python, **kwargs)

    # the child imports this file by its directory and calls main with literals
    check_s = kwargs.pop("check_seconds", LAUNCH_CHECK_SECONDS)
    here = Path(__file__).resolve()
    call = (f"main({str(target)!r}, pulses={pulses!r}, samp_freq_mhz={samp_freq_mhz!r}, "
            f"mode={mode!r}, cmap={cmap!r}, "
            f"collapse_window_samples={tuple(int(s) for s in collapse_window_samples)!r}, "
            f"**{kwargs!r})")
    script = (f"import sys; sys.path.insert(0, {str(here.parent)!r}); "
              f"from {here.stem} import main; {call}")
    proc = subprocess.Popen([python or sys.executable, "-c", script],
                            stderr=subprocess.PIPE)

    # a window that never appears otherwise looks like one still starting up
    deadline = time.monotonic() + check_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print(f"[visualize_wfs] viewer exited immediately (rc={proc.returncode})")
            print(proc.stderr.read().decode(errors="replace").strip())
            break
        time.sleep(0.1)
    return proc


# ── run me ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # list_saves()

    main(
        named("01_5ppl_loc_dose01_0.h5"),   # newest, oldest, or named("...")
        pulses                  = (0,100),       # (start, stop), or None for all of them
        samp_freq_mhz           = None,           # MHz; None reads it out of the file
        mode                    = WAVEFIELD,      # TRACES or WAVEFIELD
        cmap                    = "viridis",      # wavefield colormap; see CMAPS
        collapse_window_samples = None,           # samples, (start, stop) CF collapse search; None: no marker
    )
