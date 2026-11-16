"""Tissue characterization: pulses one location needs to reach a damage fraction.

Each characterization point is one bulk-save .h5 of repeated pulses at a fixed
location. Per point, rcvproc picks the strongest coherence-factor (CF) peak in
a collapse window, pairs it with a nucleation fixed at one sample for every
pulse, and fits the two-network elastic spring model ("2spring": two springs,
no viscosity) to collapse time vs pulses delivered. The per-point damage
curves D_i(n) are averaged, and N is the first pulse count where the mean
reaches the target.

The damage target can be set on either network alone, D_k(n) = 1 - (1 - phi_k)**n,
or on the combined modulus. Spring 1 is the faster-decaying network (larger
phi), spring 2 the slower; rcvproc stores networks phi-ascending, so spring 1
is its phi_1 and spring 2 its phi_0.

`pulses=(start, stop)` restricts the fit to that pulse range. Dose stays the
absolute pulse index, since the excluded pulses were still delivered.

Curves are averaged, not parameters: phi and G of different points do not
combine into a meaningful model. Dose is `pulse_idx`, pulses already delivered,
so D(0) = 0 (rcvproc docs/open_issues.md #2).

Known weaknesses inherited from rcvproc (docs/open_issues.md):
  * CF always returns a peak, even on a pulse with no bubble; nothing rejects it.
  * A flat lifespan curve still fits a plausible nonzero damage (#1). Check the
    per-point fits and D at the last recorded pulse before trusting N.
  * The fit's differential evolution is not fully converged (#3); rerunning
    with another `seed` shows how stable a point is.

The collapse peak chosen here is the one `visualize_wfs.py` marks when given
the same `collapse_window_samples`; both call `rcvproc.detect.cf_detect` with
`max_events_per_pulse=1`.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rcvproc.core import DamageFit, EventRecord, EventSet, LifespanCurve, analytic
from rcvproc.damage import damage_fraction, fit_curve
from rcvproc.detect import cf_detect
from rcvproc.load_data import load
from rcvproc.metrics import get_lifespan, pair_events
from rcvproc.visualize.damage import plot_fit

MODEL_LABEL = "2spring"     # two elastic networks, no viscosity
DOSE_MAX    = 20_000        # pulses; the averaged curve is searched up to here
SPRINGS     = (1, 2, None)  # 1: fast network, 2: slow network, None: combined


@dataclass
class PointFit:
    """One characterization point: its file, its lifespan curve and its fit."""
    path: Path
    loc_id: str
    n_pls: int
    pulses: tuple[int, int]
    curve: LifespanCurve
    fit: DamageFit


@dataclass
class Characterization:
    """Result of `characterize`: per-point fits, the averaged curve and N."""
    points: list[PointFit]
    dose: np.ndarray            # (n_dose,) pulses delivered, 0..DOSE_MAX
    damage: np.ndarray          # (n_point, n_dose)
    damage_mean: np.ndarray     # (n_dose,)
    target_damage: float
    spring: int | None
    n_target: int
    figures: list[plt.Figure]


def collapse_events(acq, collapse_window_samples: tuple[int, int]) -> EventSet:
    """Strongest CF peak per pulse inside the collapse window.

    :param acq: loaded acquisition
    :type acq: rcvproc.core.Acquisition

    :param collapse_window_samples: (start, stop) sample indices of the search
    :type collapse_window_samples: tuple[int, int]

    :returns: one collapse record per pulse, with times
    :rtype: EventSet
    """
    return cf_detect(acq, event_type="collapse",
                     window_samples=tuple(int(s) for s in collapse_window_samples),
                     max_events_per_pulse=1)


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


def fit_point(path: str | Path, collapse_window_samples: tuple[int, int],
              nuc_sample: int, pulses: tuple[int | None, int | None] | None = None,
              seed: int = 0) -> PointFit:
    """Load one characterization .h5, detect collapses and fit the 2spring model.

    The waveforms (~1 GB for 1000 pulses) are dropped once the events are paired.

    :param path: bulk-save .h5 of one characterization point
    :type path: str | Path

    :param collapse_window_samples: (start, stop) sample indices of the CF
        collapse search; start must be after `nuc_sample`
    :type collapse_window_samples: tuple[int, int]

    :param nuc_sample: fixed nucleation sample index
    :type nuc_sample: int

    :param pulses: (start, stop) pulse indices to fit, stop exclusive; None,
        or None in either slot, for the file's own bound
    :type pulses: tuple[int | None, int | None] | None

    :param seed: differential-evolution seed of the fit
    :type seed: int

    :returns: the point's curve and fit
    :rtype: PointFit
    """
    if not nuc_sample < collapse_window_samples[0] < collapse_window_samples[1]:
        raise ValueError(f"need nuc_sample < collapse window start < stop, got "
                         f"{nuc_sample}, {collapse_window_samples}")

    path = Path(path)
    acq = load(path)
    if acq.samp_freq_mhz is None:
        raise ValueError(f"{path.name} records no sampling rate")
    n_pls, loc_id = acq.n_pls, acq.loc_id or path.stem

    start, stop = pulses if pulses is not None else (None, None)
    start = 0 if start is None else int(start)
    stop = n_pls if stop is None else min(int(stop), n_pls)
    if not 0 <= start < stop:
        raise ValueError(f"empty pulse range {pulses} for {n_pls} pulses")

    col = in_range(collapse_events(acq, collapse_window_samples), (start, stop))
    nuc = in_range(fixed_nucleation(acq, nuc_sample), (start, stop))
    bubbles = pair_events(acq, nuc, col, "nearest_after")
    del acq

    curve = get_lifespan(bubbles)
    fit = fit_curve(curve, x="pulse_idx", n_network=2, viscous=False, seed=seed)
    return PointFit(path=path, loc_id=loc_id, n_pls=n_pls, pulses=(start, stop),
                    curve=curve, fit=fit)


def spring_name(spring: int | None) -> str:
    """Label for a damage target, as used in the report and plots.

    :param spring: 1 (fast network), 2 (slow network) or None (combined)
    :type spring: int | None

    :returns: a short human-readable name
    :rtype: str
    """
    return {1: "spring 1 (fast)", 2: "spring 2 (slow)", None: "combined"}[spring]


def spring_damage(fit: DamageFit, dose: np.ndarray, spring: int | None) -> np.ndarray:
    """Damage fraction of one network, or of the combined modulus, vs pulses.

    One network's damage is the fraction of its springs broken,
    1 - (1 - phi)**n; the combined value is rcvproc's 1 - G(n)/G(0).

    :param fit: a point's fit, holding the 2spring candidate
    :type fit: DamageFit

    :param dose: pulses delivered
    :type dose: np.ndarray with shape (n_dose,)

    :param spring: 1 (fast network), 2 (slow network) or None (combined)
    :type spring: int | None

    :returns: damage fraction at each dose
    :rtype: np.ndarray with shape (n_dose,)
    """
    if spring not in SPRINGS:
        raise ValueError(f"spring must be one of {SPRINGS}, got {spring!r}")
    if spring is None:
        return damage_fraction(fit, dose, label=MODEL_LABEL)

    p = fit.candidate(MODEL_LABEL).as_dict()
    phi = max(p["phi_0"], p["phi_1"]) if spring == 1 else min(p["phi_0"], p["phi_1"])
    return 1.0 - (1.0 - phi) ** np.asarray(dose, dtype=float)


def free_path(path: Path) -> Path:
    """`path`, or the first `<stem>_<k><suffix>` that does not exist yet.

    :param path: preferred file name
    :type path: Path

    :returns: a path nothing has been written to
    :rtype: Path
    """
    k = 1
    out = path
    while out.exists():
        out = path.with_name(f"{path.stem}_{k}{path.suffix}")
        k += 1
    return out


def first_reaching(dose: np.ndarray, damage: np.ndarray, target: float) -> int:
    """First pulse count at which a damage curve reaches `target`.

    :param dose: pulses delivered, ascending integers
    :type dose: np.ndarray with shape (n_dose,)

    :param damage: damage fraction at each dose
    :type damage: np.ndarray with shape (n_dose,)

    :param target: damage fraction to reach
    :type target: float

    :returns: the pulse count, or -1 when the curve never gets there
    :rtype: int
    """
    hit = np.flatnonzero(damage >= target)
    return int(dose[hit[0]]) if hit.size else -1


def write_params_csv(points: list[PointFit], csv_path: Path,
                     collapse_window_samples: tuple[int, int], nuc_sample: int,
                     seed: int, target_damage: float, spring: int | None,
                     dose: np.ndarray, damage: np.ndarray) -> None:
    """One row per point: settings, 2spring parameters, fit scores and per-point N.

    Damage columns are for the target spring.

    Refuses to overwrite: a derived table in save_data is a record too.

    :param points: the fitted points
    :type points: list[PointFit]

    :param csv_path: file to create
    :type csv_path: Path

    :param collapse_window_samples: collapse search window used
    :type collapse_window_samples: tuple[int, int]

    :param nuc_sample: fixed nucleation sample used
    :type nuc_sample: int

    :param seed: fit seed used
    :type seed: int

    :param target_damage: target damage fraction
    :type target_damage: float

    :param spring: which network the target applies to; see `spring_damage`
    :type spring: int | None

    :param dose: dose axis of `damage`
    :type dose: np.ndarray with shape (n_dose,)

    :param damage: per-point damage curves
    :type damage: np.ndarray with shape (n_point, n_dose)

    :returns: nothing; writes the file
    :rtype: None
    """
    if csv_path.exists():
        raise FileExistsError(f"{csv_path} exists; pass a new csv_path")

    rows = []
    for p, d in zip(points, damage):
        cand = p.fit.candidate(MODEL_LABEL)
        last = min(p.n_pls - 1, int(dose[-1]))
        rows.append({
            "loc_id": p.loc_id, "file": p.path.name, "n_pls": p.n_pls,
            "fit_start_pulse": p.pulses[0], "fit_stop_pulse": p.pulses[1],
            "n_lifespans": len(p.curve.pulse_idx),
            "collapse_start_sample": collapse_window_samples[0],
            "collapse_stop_sample": collapse_window_samples[1],
            "nuc_sample": nuc_sample, "seed": seed, "model": MODEL_LABEL,
            **cand.as_dict(),
            "cost": cand.cost, "aic": cand.aic, "bic": cand.bic,
            "target_spring": spring_name(spring),
            "damage_at_last_pulse": float(d[last]),
            "target_damage": target_damage,
            "n_to_target": first_reaching(dose, d, target_damage),
        })

    with open(csv_path, "x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_point_fits(points: list[PointFit]) -> plt.Figure:
    """Collapse time vs pulses for every point, with its 2spring fit.

    :param points: the fitted points
    :type points: list[PointFit]

    :returns: the figure, not shown
    :rtype: plt.Figure
    """
    n = len(points)
    n_col = min(3, n)
    n_row = int(np.ceil(n / n_col))
    fig, axes = plt.subplots(n_row, n_col, figsize=(5.0 * n_col, 3.8 * n_row),
                             squeeze=False)
    for ax, p in zip(axes.flat, points):
        plot_fit(p.fit, p.curve, ax=ax, labels=[MODEL_LABEL])
        ax.set_title(p.loc_id, fontsize=9)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_damage_curves(result: Characterization) -> plt.Figure:
    """Per-point damage curves, their mean, the target and N.

    :param result: output of `characterize`
    :type result: Characterization

    :returns: the figure, not shown
    :rtype: plt.Figure
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x = result.dose + 1.0                           # +1 so dose 0 sits on a log axis
    for p, d in zip(result.points, result.damage):
        ax.semilogx(x, d, lw=1.0, alpha=0.7, label=p.loc_id)
    ax.semilogx(x, result.damage_mean, color="k", lw=2.2, label="mean")

    ax.axhline(result.target_damage, color="0.4", ls="--", lw=1.0)
    if result.n_target >= 0:
        ax.axvline(result.n_target + 1, color="r", ls="--", lw=1.0,
                   label=f"N = {result.n_target}")
    else:
        ax.set_title(f"mean never reaches D = {result.target_damage:g} "
                     f"within {int(result.dose[-1])} pulses", color="r")
    n_rec = max(p.n_pls for p in result.points)
    if n_rec < x[-1]:
        ax.axvspan(n_rec, x[-1], color="0.9", zorder=0, label="beyond recorded pulses")

    ax.set_xlabel("pulses delivered + 1")
    ax.set_ylabel(f"damage fraction, {spring_name(result.spring)}")
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def characterize(paths: list[str | Path], collapse_window_samples: tuple[int, int],
                 nuc_sample: int, target_damage: float, csv_path: str | Path,
                 spring: int | None = 1,
                 pulses: tuple[int | None, int | None] | None = None, seed: int = 0,
                 dose_max: int = DOSE_MAX) -> Characterization:
    """Fit every characterization point and find the pulses N to reach `target_damage`.

    N is the first integer pulse count where the mean of the per-point damage
    curves of `spring` reaches the target, so it is rounded up by construction.
    Prints a per-point table and warns when N lies beyond the recorded pulses,
    where the curve is an extrapolation of the fit. When the target is never
    reached, N is -1 and the figures are still made.

    :param paths: one bulk-save .h5 per characterization point
    :type paths: list[str | Path]

    :param collapse_window_samples: (start, stop) sample indices of the CF
        collapse search
    :type collapse_window_samples: tuple[int, int]

    :param nuc_sample: fixed nucleation sample index for every pulse
    :type nuc_sample: int

    :param target_damage: damage fraction to reach, in (0, 1)
    :type target_damage: float

    :param csv_path: .csv for the fitted parameters, one row per point; an
        existing file is never overwritten, a `_<k>` suffix is added instead
    :type csv_path: str | Path

    :param spring: network the target applies to: 1 (fast), 2 (slow) or
        None (combined modulus)
    :type spring: int | None

    :param pulses: (start, stop) pulse indices fitted at every point, stop
        exclusive; None fits all of them
    :type pulses: tuple[int | None, int | None] | None

    :param seed: differential-evolution seed of every fit
    :type seed: int

    :param dose_max: largest pulse count searched
    :type dose_max: int

    :returns: per-point fits, damage curves, N and the two figures (not shown)
    :rtype: Characterization
    """
    if not 0.0 < target_damage < 1.0:
        raise ValueError(f"target_damage must lie in (0, 1), got {target_damage}")
    if spring not in SPRINGS:
        raise ValueError(f"spring must be one of {SPRINGS}, got {spring!r}")
    csv_path = free_path(Path(csv_path))

    points = []
    for path in paths:
        # progress goes to stderr so a captured stdout holds only the report
        print(f"fitting {Path(path).name} ...", file=sys.stderr, flush=True)
        points.append(fit_point(path, collapse_window_samples, nuc_sample, pulses, seed))

    dose = np.arange(dose_max + 1, dtype=float)                                     # (n_dose,)
    damage = np.array([spring_damage(p.fit, dose, spring) for p in points])    # (n_point, n_dose)
    damage_mean = damage.mean(axis=0)                                               # (n_dose,)
    n_target = first_reaching(dose, damage_mean, target_damage)

    write_params_csv(points, csv_path, collapse_window_samples, nuc_sample, seed,
                     target_damage, spring, dose, damage)

    print(f"=== CHARACTERIZATION: {len(points)} points, target D = {target_damage:g}, "
          f"{spring_name(spring)} ===")
    print(f"  {'loc_id':<28s} {'pulses':>6s} {'D(last)':>8s} {'N_i':>7s}")
    for p, d in zip(points, damage):
        last = min(p.n_pls - 1, dose_max)
        print(f"  {p.loc_id:<28s} {p.n_pls:>6d} {d[last]:8.3f} "
              f"{first_reaching(dose, d, target_damage):>7d}")
    if n_target < 0:
        print(f"  mean curve never reaches {target_damage:g} within {dose_max} pulses")
    else:
        print(f"  -> N = {n_target} pulses (mean curve)")
        if n_target >= min(p.n_pls for p in points):
            print("  *** N is beyond the recorded pulses: extrapolated from the fit ***")
    print(f"  parameters written to {csv_path}")

    result = Characterization(points=points, dose=dose, damage=damage,
                              damage_mean=damage_mean, target_damage=target_damage,
                              spring=spring, n_target=n_target, figures=[])
    result.figures = [plot_point_fits(points), plot_damage_curves(result)]
    return result
