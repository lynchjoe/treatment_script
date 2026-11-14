"""Speckle-tracking events recorded beside the VPETS interrogation pulse (exp 4 baseline).

One iteration, after E0 (``interrogation``, built by common/events.py)::

    E1-E8  rim1 rim5 rim3 rim7 rim0 rim4 rim2 rim6   7-element rim clusters, zero delays
    E9     full                                      every usable transmit element, zero delays
    (PRF in REPEAT_PRFS_HZ only, i.e. 10 Hz raw runs)
    rim1_rep rim5_rep rim3_rep rim7_rep              diagonal clusters again, REPEAT_DELAY_S after
                                                     their first copy (velocity doublet, de-aliasing)

Every event receives on all stored channels, SPECKLE_RX_START_S after its own fire, for
SPECKLE_RX_DURATION_S at SPECKLE_FS_HZ (speckle_spec_final.md C.1). "Zero delays" =
``focus_m=None`` -> ``fireAt(memidx=0)``: on the spherical cap that focuses at the geometric
focus (spec A.4 correction).

Element selection is a rule on liverArrayConfig.csv coordinates (spec C.1), never a list:
cluster k = the N_SUB usable elements nearest, in projected x-y, to the point
RIM_FRAC x (AX cos phi_k, AY sin phi_k), phi_k = 45 deg x k, with AX, AY the largest |x|, |y|
of the whole array. "Usable" = not BadTxDev, not BadRxDev (the cluster is also a receive
sub-aperture), not a dead transmitter (config.TX_DEAD_ELEMENTS / calibration ``tx_dead_elements``). A bad element at the rule point is therefore
skipped and the next-nearest usable element joins the cluster: the cluster keeps N_SUB
elements but its centroid shifts toward the good side (``cluster_report`` gives the shift;
the analysis uses the elements actually recorded in the run file, so its look vectors stay
right). Element [0] of each cluster is its "centre element" (EMBC 2006 receive).

Timing. ``array_io.iteration_layout`` gives each event its minimum duration (receive end +
EVENT_GUARD_S), so spacing beyond that is made by delaying an event's own fire inside its
sync command (TxGroup.at_s = pad, receive start = pad + SPECKLE_RX_START_S). DELTA_EV_S is
the nominal fire-to-fire spacing; None = back to back at the layer minimum. The boards add
~90 us per receiving command on top (DESIGN.md 5); board stamps record the truth.

Charge times, gains and spacing are PLACEHOLDERS to be set at the bench (spec C.1: charge
until the gated beam sum is >= 20 dB above noise without clipping; E9 below P_FULL_MAX by
``t.queryFocalPressure``; spacing from the reverberation check).
"""

from __future__ import annotations

import functools

import numpy as np

from . import config as C
from .array_io import EventSpec, TxGroup, interrogation_event, load_element_table

# ---- transmit (PLACEHOLDERS: set at experiment time) --------------------------------
CT_SPECKLE_S        = 0.4e-6                      # s, rim clusters; = interrogation ct until the SNR bench step
CT_FULL_S           = 0.12e-6                     # s, E9; liver minimum until the focal-pressure check (8x a VPETS group at equal ct)
GAIN_SPECKLE_DB     = 6.0                         # dB, ADC gain of E1-E8 and repeats
GAIN_FULL_DB        = 6.0                         # dB, ADC gain of E9
DELTA_EV_S          = None                        # s, nominal fire-to-fire spacing; None = layer minimum (receive end + guard)

# ---- receive gate (spec C.1) ----------------------------------------------------------
SPECKLE_RX_START_S  = 120e-6                      # s after the event's own fire
SPECKLE_RX_DURATION_S = 80e-6                     # s -> 400 samples, same as E0: sukesChip cuts a bulk page at ONE record length (SC utils/plotting/dataProcessor.py:1324)
SPECKLE_FS_HZ       = 5e6                         # Hz

# ---- rim-cluster rule (spec C.1) -------------------------------------------------------
RIM_FRAC            = 0.85                        # fraction of the array's x/y half-extent
N_SUB               = 7                           # elements per cluster
N_RIM               = 8                           # clusters at 45 deg steps
RIM_ORDER           = (1, 5, 3, 7, 0, 4, 2, 6)    # firing order: diagonal set first, opposite pairs consecutive
DIAG                = (1, 3, 5, 7)                # the "diagonal" clusters (faithful 4 x 7 set, S1 looks)
INCLUDE_FULL        = True                        # E9 (droppable, spec B recommendation)

# ---- 10 Hz velocity doublet (spec C.6) -----------------------------------------------
REPEAT_PRFS_HZ      = (10.0,)                     # Hz, the raw rates that get the repeats (config.RAW_PRFS_HZ = 50, 10):
                                                  # at 50 Hz a 25 mm/s along-beam step is 0.4 T0 < T0/2 (no aliasing), at 10 Hz 2 T0
REPEAT_DELAY_S      = 10e-3                       # s, repeat fire minus first-copy fire
REPEAT_SUFFIX       = "_rep"
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "common.speckle_events")



def wants_repeats(prf_hz: float) -> bool:
    """:param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :returns: this rate gets the 10 ms repeat pulses (REPEAT_PRFS_HZ)
    :rtype: bool
    """
    return any(abs(prf_hz - r) < 1e-6 for r in REPEAT_PRFS_HZ)


@functools.lru_cache(maxsize=1)
def _table() -> dict:
    t = load_element_table()
    return {k: np.array(v, copy=True) for k, v in t.items()}


def usable_masks(tx_dead: tuple = C.TX_DEAD_ELEMENTS) -> tuple[np.ndarray, np.ndarray]:
    """Transmit-usable and transmit+receive-usable element masks by devIdx.

    :param tx_dead: elements that do not transmit although not BadTx (calibration.tx_dead, ChannelMap.tx_dead)
    :type tx_dead: tuple of int
    :returns: (good_tx (n_el,) bool, good_tr (n_el,) bool)
    :rtype: tuple of ndarray
    """
    t = _table()
    dead = np.zeros(len(t["bad_tx"]), bool)
    dead[list(tx_dead)] = True
    good_tx = ~t["bad_tx"] & ~dead
    return good_tx, good_tx & ~t["bad_rx"]


def rim_point(k: int) -> np.ndarray:
    """:param k: cluster index 0..N_RIM-1
    :type k: int
    :returns: the rule point in projected x-y, (2,) m
    :rtype: ndarray
    """
    xy = _table()["xyz_m"][:, :2]
    ax, ay = np.abs(xy).max(axis=0)
    phi = 2 * np.pi * k / N_RIM
    return RIM_FRAC * np.array([ax * np.cos(phi), ay * np.sin(phi)])


@functools.lru_cache(maxsize=None)
def rim_cluster(k: int, tx_dead: tuple = C.TX_DEAD_ELEMENTS) -> tuple:
    """N_SUB usable elements nearest the rule point of cluster k, nearest first
    (array_io.rim_cluster_elements applies the same rule for the "rim" channel set).

    :param k: cluster index 0..N_RIM-1
    :type k: int
    :param tx_dead: non-transmitting elements
    :type tx_dead: tuple of int
    :returns: devIdx, nearest first (element [0] = centre element)
    :rtype: tuple of int
    """
    xy = _table()["xyz_m"][:, :2]
    idx = np.flatnonzero(usable_masks(tuple(tx_dead))[1])
    d = np.linalg.norm(xy[idx] - rim_point(k), axis=1)
    return tuple(int(i) for i in idx[np.argsort(d, kind="stable")[:N_SUB]])


def cluster_report(tx_dead: tuple = C.TX_DEAD_ELEMENTS) -> list[dict]:
    """Per cluster: elements, centroid shift from the all-elements rule (how far bad
    elements pushed it), tilt of its mean direction from the acoustic axis.

    :returns: one dict per cluster k
    :rtype: list of dict
    """
    t = _table()
    xyz, xy = t["xyz_m"], t["xyz_m"][:, :2]
    out = []
    for k in range(N_RIM):
        els = np.array(rim_cluster(k, tuple(tx_dead)))
        ideal = np.argsort(np.linalg.norm(xy - rim_point(k), axis=1), kind="stable")[:N_SUB]
        u = -xyz[els] / np.linalg.norm(xyz[els], axis=1, keepdims=True)
        a = u.mean(0)
        out.append({"k": k, "elements": els.tolist(), "skipped_bad": sorted(set(ideal.tolist()) - set(els.tolist())),
                    "centroid_shift_m": float(np.linalg.norm(xy[els].mean(0) - xy[ideal].mean(0))),
                    "tilt_deg": float(np.degrees(np.arccos(a[2] / np.linalg.norm(a))))})
    return out


def _event(name: str, els, ct_s: float, gain_db: float, pad_s: float) -> EventSpec:
    return EventSpec(name, (TxGroup(tuple(int(e) for e in els), at_s=pad_s, ct_s=ct_s, focus_m=None),),
                     rx_start_s=pad_s + SPECKLE_RX_START_S, rx_duration_s=SPECKLE_RX_DURATION_S,
                     fs_hz=SPECKLE_FS_HZ, gain_db=gain_db, trigger=False)


def build(prf_hz: float, tx_dead: tuple = C.TX_DEAD_ELEMENTS) -> list[EventSpec]:
    """Speckle events of one iteration at this PRF, in firing order (E0 not included).

    Pads are computed against the default ``array_io.interrogation_event()`` as E0 (what
    common/events.event_list puts first). Repeats only at REPEAT_PRFS_HZ. Deterministic and
    side-effect free.

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param tx_dead: non-transmitting elements (default config.TX_DEAD_ELEMENTS; pass
        calibration.tx_dead(cal) when the session file lists others)
    :type tx_dead: tuple of int
    :returns: events
    :rtype: list of EventSpec
    """
    tx_dead = tuple(tx_dead)
    own_min = SPECKLE_RX_START_S + SPECKLE_RX_DURATION_S + C.EVENT_GUARD_S   # fire -> end of a speckle command
    delta = own_min if DELTA_EV_S is None else float(DELTA_EV_S)
    if delta < own_min - 1e-12:
        raise ValueError(f"DELTA_EV_S {delta * 1e3:.3f} ms < {own_min * 1e3:.3f} ms (receive end + guard)")
    e0 = interrogation_event()
    plan = [(f"rim{k}", rim_cluster(k, tx_dead), CT_SPECKLE_S, GAIN_SPECKLE_DB) for k in RIM_ORDER]
    if INCLUDE_FULL:
        plan.append(("full", tuple(int(i) for i in np.flatnonzero(usable_masks(tx_dead)[0])), CT_FULL_S, GAIN_FULL_DB))
    fire = [e0.tx[0].at_s + delta * (i + 1) for i in range(len(plan))]      # nominal fire times re iteration start
    if wants_repeats(prf_hz):
        n_main = len(fire)
        for k in DIAG_ORDER():
            plan.append((f"rim{k}{REPEAT_SUFFIX}", rim_cluster(k, tx_dead), CT_SPECKLE_S, GAIN_SPECKLE_DB))
            fire.append(fire[RIM_ORDER.index(k)] + REPEAT_DELAY_S)
        if fire[n_main] < fire[n_main - 1] + delta - 1e-12:
            raise ValueError("REPEAT_DELAY_S too short for the main block at this spacing")
    out, end_prev = [], e0.min_duration_s                                    # time the previous command ends
    for (name, els, ct, gain), tf in zip(plan, fire):
        pad = max(0.0, tf - end_prev)
        out.append(_event(name, els, ct, gain, pad))
        end_prev += out[-1].min_duration_s
    return out


def DIAG_ORDER() -> tuple:
    """:returns: the diagonal clusters in their firing order within RIM_ORDER
    :rtype: tuple of int
    """
    return tuple(k for k in RIM_ORDER if k in DIAG)


def fire_offsets(events: list[EventSpec], prf_hz: float) -> np.ndarray:
    """Nominal fire time of each event's first group re the iteration start (layer layout
    + at_s; excludes the ~90 us per-command board overhead).

    :param events: the whole iteration, E0 first
    :type events: list of EventSpec
    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :returns: (n_events,) s
    :rtype: ndarray
    """
    from .array_io import iteration_layout
    d = iteration_layout(events, prf_hz)
    start = np.concatenate([[0.0], np.cumsum(d)[:-1]])
    return start + np.array([min(g.at_s for g in e.tx) for e in events])
