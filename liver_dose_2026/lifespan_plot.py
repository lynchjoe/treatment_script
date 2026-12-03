#!/usr/bin/env python3.12
"""Bubble lifespan over pulses for one to three bulk saves, log-binned.

Each file is one bulk-save .h5 of repeated pulses at a fixed location. Per
file, rcvproc picks the strongest coherence-factor (CF) peak in a collapse
window on every pulse and pairs it with a nucleation fixed at one sample, so
lifespan = t_collapse - t_nucleation moves only with the collapse pick. The
per-pulse lifespans are then binned uniformly in log(pulse) with the median
taken per bin, by `rcvproc.damage.fitting.bin_log`: the compression a damage
fit applies before its optimiser runs, at that fit's default bin count. No
model is fitted here.

Every file gets its own subplot, on shared axes so the panels compare by eye.

The x axis is the pulse number, pulse index + 1, on a log scale: the first
pulse (index 0, nothing delivered before it) sits at 1. Binning is done on
the unshifted index, where bin_log applies the same + 1 itself.

The nucleation is fixed, not detected, because the acquisition is started at a
set time before it (`start_wrt_nuc` in script.py): 50 us at 5 MHz is sample
250. A CF pick of the nucleation jitters by tens of samples pulse to pulse and
would add that scatter to every lifespan.

Known weakness inherited from rcvproc: CF always returns a peak, even on a
pulse with no bubble, and nothing rejects it. A pulse whose strongest peak in
the window is not the collapse still contributes a lifespan; the median per
bin absorbs isolated ones. `visualize_wfs.py` marks the same pick when given
the same `collapse_window_samples`.

Running it
----------
Edit the `main(...)` call at the bottom and hit Run. Files are named by path,
or by bare save name (with or without .h5) looked up in SAVE_DIR. The
interpreter is /usr/local/bin/python3.12 or the framework python3.12.
"""

from __future__ import annotations

import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter

from rcvproc.core import EventRecord, EventSet, LifespanCurve, analytic
from rcvproc.damage.fitting import bin_log
from rcvproc.detect import cf_detect
from rcvproc.load_data import load
from rcvproc.metrics import get_lifespan, pair_events

SAVE_DIR        = Path("/Users/joel/research/treatment_script/liver_dose_2026/save_data")

NUC_SAMPLE      = 250           # samples, fixed nucleation: start_wrt_nuc of 50 us at 5 MHz
COLLAPSE_WINDOW = (625, 1750)   # samples, (start, stop) of the CF collapse search
N_BINS          = 80            # log(pulse) bins at most; bin_log's and the damage fit's default
MAX_FILES       = 3             # panels in one figure

BIN_COLOR       = "#1f4e79"     # binned medians; rcvproc.visualize.style.BIN_COLOR
PULSE_COLOR     = "#8a8f98"     # per-pulse lifespans, drawn behind the bins

FOOTER_LINE_IN    = 0.19        # in, height of one 9 pt footer line with its spacing
FOOTER_PAD_IN     = 0.10        # in, gap between the figure's bottom edge and the footer
NOTE_CHARS_PER_IN = 13          # 9 pt characters that fit in one inch of figure width


def resolve(name: str | Path, save_dir: str | Path = SAVE_DIR) -> Path:
    """One bulk save by path or by bare name.

    :param name: a full or relative path, or a save name in `save_dir` with
        or without the .h5 extension
    :type name: str | Path

    :param save_dir: directory a bare name is looked up in
    :type save_dir: str | Path

    :returns: the resolved path; raises FileNotFoundError when nothing matches
    :rtype: Path
    """
    for cand in (Path(name), Path(save_dir) / str(name), Path(save_dir) / f"{name}.h5"):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"no such bulk save: {name} (looked in {save_dir})")


def fixed_nucleation(acq, nuc_sample: int) -> EventSet:
    """A nucleation at the same sample index on every pulse.

    :param acq: loaded acquisition; only its pulse count, loc_id and sampling
        rate are used
    :type acq: rcvproc.core.Acquisition

    :param nuc_sample: nucleation sample index, from the start of the record
    :type nuc_sample: int

    :returns: one nucleation record per pulse, with times
    :rtype: EventSet
    """
    records = [EventRecord(event_type="nucleation", pls_idx=i, sample_idx=int(nuc_sample),
                           loc_id=acq.loc_id) for i in range(acq.n_pls)]
    events = EventSet(records=records,
                      provenance=analytic("fixed_nucleation", sample_idx=int(nuc_sample)),
                      loc_id=acq.loc_id, array_id=acq.array_id)
    return events.with_times(acq.samp_freq_mhz)


def in_range(events: EventSet, pulses: tuple[int, int]) -> EventSet:
    """The events whose pulse index lies in [start, stop).

    :param events: events with absolute pulse indices
    :type events: EventSet

    :param pulses: (start, stop) pulse range
    :type pulses: tuple[int, int]

    :returns: a copy holding only the records in range
    :rtype: EventSet
    """
    return replace(events, records=[r for r in events.records
                                    if pulses[0] <= r.pls_idx < pulses[1]])


def lifespan_curve(path: str | Path, collapse_window_samples: tuple[int, int] = COLLAPSE_WINDOW,
                   nuc_sample: int = NUC_SAMPLE,
                   pulses: tuple[int | None, int | None] | None = None) -> LifespanCurve:
    """Load one bulk save and reduce it to one lifespan per pulse.

    The waveforms (~500 MB for 500 pulses) are dropped once the events are
    paired. Pulse indices stay absolute when `pulses` cuts the range.

    :param path: bulk-save .h5 of one location
    :type path: str | Path

    :param collapse_window_samples: (start, stop) sample indices of the CF
        collapse search; start must be after `nuc_sample`
    :type collapse_window_samples: tuple[int, int]

    :param nuc_sample: fixed nucleation sample index
    :type nuc_sample: int

    :param pulses: (start, stop) pulse indices to keep, stop exclusive; None,
        or None in either slot, for the file's own bound
    :type pulses: tuple[int | None, int | None] | None

    :returns: lifespan per pulse; `loc_id` falls back to the file stem
    :rtype: LifespanCurve
    """
    if not nuc_sample < collapse_window_samples[0] < collapse_window_samples[1]:
        raise ValueError(f"need nuc_sample < collapse window start < stop, got "
                         f"{nuc_sample}, {collapse_window_samples}")

    path = Path(path)
    acq = load(path)
    if acq.samp_freq_mhz is None:
        raise ValueError(f"{path.name} records no sampling rate")
    n_pls = acq.n_pls

    start, stop = pulses if pulses is not None else (None, None)
    start = 0 if start is None else int(start)
    stop = n_pls if stop is None else min(int(stop), n_pls)
    if not 0 <= start < stop:
        raise ValueError(f"empty pulse range {pulses} for {n_pls} pulses")

    col = cf_detect(acq, event_type="collapse",
                    window_samples=tuple(int(s) for s in collapse_window_samples),
                    max_events_per_pulse=1)
    nuc = fixed_nucleation(acq, nuc_sample)
    bubbles = pair_events(acq, in_range(nuc, (start, stop)), in_range(col, (start, stop)),
                          "nearest_after")
    del acq

    curve = get_lifespan(bubbles)
    return replace(curve, loc_id=curve.loc_id or path.stem)


def plot_lifespans(curves: list[LifespanCurve], n_bins: int = N_BINS,
                   show_pulses: bool = False, note: str = "") -> plt.Figure:
    """Log-binned median lifespan against pulse number, one panel per curve.

    Panels share both axes. x is pulse index + 1 on a log scale (module
    docstring); the bins are `bin_log`'s, taken on the unshifted index.

    :param curves: one to MAX_FILES lifespan curves, drawn left to right
    :type curves: list[LifespanCurve]

    :param n_bins: at most this many log(pulse) bins per curve
    :type n_bins: int

    :param show_pulses: also draw every pulse's own lifespan, faint, behind
        the binned points, with one legend under the panels
    :type show_pulses: bool

    :param note: detection settings, written small under the panels and
        wrapped to the figure width; empty for none
    :type note: str

    :returns: the figure, not shown
    :rtype: plt.Figure
    """
    if not 1 <= len(curves) <= MAX_FILES:
        raise ValueError(f"need 1 to {MAX_FILES} curves, got {len(curves)}")

    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(2.0 + 4.6 * n, 5.0), sharex=True, sharey=True,
                             squeeze=False)
    for ax, curve in zip(axes[0], curves):
        pulse_idx = curve.pulse_idx.astype(float)                   # (n_point,)
        lifespan_us = curve.lifespan_us                             # (n_point,)
        if show_pulses:
            ax.plot(pulse_idx + 1.0, lifespan_us, ".", ms=3, alpha=0.5, color=PULSE_COLOR,
                    label="per pulse", zorder=1)

        # binning the unshifted index, as the damage fit does
        bin_pulse, bin_us, _ = bin_log(pulse_idx, lifespan_us, n_bins=n_bins)   # (n_bin,) each
        ax.plot(bin_pulse + 1.0, bin_us, "o", ms=5, color=BIN_COLOR, mec="white", mew=0.6,
                label="log-binned median", zorder=3)

        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{curve.loc_id}\n{len(curve)} pulses, {len(bin_pulse)} bins", fontsize=11)
        ax.set_xlabel("pulse number (index + 1)", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.grid(True, which="major", color="0.88", lw=0.8)
        ax.grid(True, which="minor", axis="x", color="0.94", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("lifespan (us)", fontsize=11)

    # footer under the panels: the note wrapped to the figure width, legend above it
    width_in, height_in = fig.get_size_inches()
    lines = textwrap.wrap(note, width=int(width_in * NOTE_CHARS_PER_IN)) if note else []
    note_frac = len(lines) * FOOTER_LINE_IN / height_in
    legend_frac = FOOTER_LINE_IN * 1.4 / height_in if show_pulses else 0.0
    pad_frac = FOOTER_PAD_IN / height_in
    fig.tight_layout(rect=(0.0, pad_frac + note_frac + legend_frac, 1.0, 1.0))
    if lines:
        fig.text(0.5, pad_frac, "\n".join(lines), ha="center", va="bottom", fontsize=9,
                 color="0.35", linespacing=1.3)
    if show_pulses:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False,
                   bbox_to_anchor=(0.5, pad_frac + note_frac), borderaxespad=0.0)
    return fig


def main(files: list[str | Path],
         collapse_window_samples: tuple[int, int] = COLLAPSE_WINDOW,
         nuc_sample: int = NUC_SAMPLE,
         pulses: tuple[int | None, int | None] | None = None,
         n_bins: int = N_BINS, show_pulses: bool = False,
         save_dir: str | Path = SAVE_DIR) -> plt.Figure:
    """Plot the binned lifespan curve of each file and block until the window closes.

    :param files: one to MAX_FILES bulk saves, each a path or a bare save
        name in `save_dir`
    :type files: list[str | Path]

    :param collapse_window_samples: (start, stop) sample indices of the CF
        collapse search
    :type collapse_window_samples: tuple[int, int]

    :param nuc_sample: fixed nucleation sample index for every pulse
    :type nuc_sample: int

    :param pulses: (start, stop) pulse indices drawn from every file, stop
        exclusive; None for all of them
    :type pulses: tuple[int | None, int | None] | None

    :param n_bins: at most this many log(pulse) bins per file
    :type n_bins: int

    :param show_pulses: also draw every pulse's own lifespan behind the bins
    :type show_pulses: bool

    :param save_dir: directory a bare save name is looked up in
    :type save_dir: str | Path

    :returns: the figure, after its window has closed
    :rtype: plt.Figure
    """
    if isinstance(files, (str, Path)):
        files = [files]
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"need 1 to {MAX_FILES} files, got {len(files)}")
    paths = [resolve(f, save_dir) for f in files]

    curves = []
    for path in paths:
        print(f"reading {path.name} ...", file=sys.stderr, flush=True)
        curves.append(lifespan_curve(path, collapse_window_samples, nuc_sample, pulses))

    note = (f"nucleation fixed at sample {nuc_sample}; strongest CF peak in samples "
            f"{collapse_window_samples[0]}-{collapse_window_samples[1]} as collapse; "
            f"median per log(pulse) bin, {n_bins} bins at most")
    fig = plot_lifespans(curves, n_bins=n_bins, show_pulses=show_pulses, note=note)
    plt.show()
    return fig


# ── run me ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main(
        [                                           # 1 to 3 saves: paths, or names in SAVE_DIR
            "05_15ppl_loc_dose01_0.h5",
            "05_15ppl_loc_dose02_0.h5",
            "05_15ppl_loc_dose03_0.h5",

            
        ],
        collapse_window_samples = COLLAPSE_WINDOW,  # samples, (start, stop) CF collapse search
        nuc_sample              = NUC_SAMPLE,       # samples, fixed nucleation
        pulses                  = None,             # (start, stop) pulse indices, or None for all
        n_bins                  = N_BINS,           # log(pulse) bins at most
        show_pulses             = False,            # True: every pulse's lifespan behind the bins
    )
