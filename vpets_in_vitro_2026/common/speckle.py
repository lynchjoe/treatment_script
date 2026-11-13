"""Offline speckle tracking on all-element records: sub-aperture looks, 3-D track, detection-only
scores and the latency model (speckle_spec_final.md = SPEC; section numbers below are SPEC's).

Mental model (SPEC 0): one equation per look, tau = (a_tx + a_rx) . d / c, where a_tx, a_rx are
the mean unit vectors from the transmitting / receiving elements to the focus and d is the
displacement of the scatterers in the gate. A look is (event or summed events, receive set).
K >= 3 non-coplanar looks give d by weighted least squares (C.3).

Pipeline:
1. ``LookBank``: per phase, per look, the native-rate beam sum of every iteration: int16 ->
   float64, minus the per-channel median of the first BASELINE_S, zero-phase band-pass
   (|H|^2 of a 63-tap FIR applied in the frequency domain = filtfilt without edge effects
   at the gate), each channel shifted EARLIER by RX_OFFSET_SIGN x 2 x SyncLagCorr x 10 ns
   (ChannelMap.rx_offset_s, DESIGN.md 2), summed over the receive set. Sample 0 is at
   rx_start - at_s after the fire. No receive focusing delay is needed for p = 0 (all
   elements are on the R sphere about the focus).
2. ``calibrate``: gate centre per look = nominal 2R/c + a common system delay t_sys
   (T_SYS_S, or a calibrated value passed in, e.g. from a focal point reflector, SPEC C.1).
   [D] Deviation from SPEC C.3, which finds the centre as the argmax of the reference-mean
   envelope: on speckle that argmax (or centroid) scatters by +-3-10 us between scatterer
   realisations even for the full-aperture beam (checked on the synthetic phantom, true
   offset 0), because a 7.5 mm focal depth of field gives no envelope peak that stands
   out of speckle. The argmax estimate is still computed and reported (``t_sys_est_s``).
   Noise per look from a band with no echo energy; -6 dB fractional bandwidth B for the
   Walker-Trahey sigma.
3. ``track``: coarse (envelope NCC around the velocity prediction) -> fine (RF NCC within
   T0/2, parabolic peak on an UPSAMPLE x grid), per-look validity, WLS with CRLB weights,
   whole-cycle hop search across looks, keyframe reference with optional Bour-style
   absolute reset to the first test frame (home), optional velocity doublet seeding the
   prediction (10 Hz repeats), failed-frame flags. ``faithful`` reproduces Pernot 2004:
   RF-only NCC on the native grid within +-1.5 T0, previous-frame reference, unweighted
   pseudo-inverse, no rejection.
4. Detection-only scores (C.4): ``s1_scores`` (1 - pooled max NCC vs a reference, any lag
   tolerance), ``s2_scores`` (RMS of accumulated per-look shifts, no inversion),
   Thomas-literal = s1 on the full-aperture beam sum.
5. ``latency``: acquisition latency per estimate (C.5).

Choices of this module where SPEC leaves room are marked [D] in the constants. All
waveform arithmetic is float64 (decisions: the int16 wraparound bug).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, stats

from . import config as C

# ---- signal model -----------------------------------------------------------------------
F0_HZ            = C.F0_HZ                          # Hz
T0_S             = 1.0 / F0_HZ                      # s, RF period; NCC peaks repeat every T0
BAND_HZ          = (0.35e6, 1.15e6)                 # Hz, band-pass (C.3 step 2)
FIR_TAPS         = 63
BASELINE_S       = 10e-6                            # s, per-channel median baseline from the window start
NOISE_BAND_HZ    = (1.7e6, 2.4e6)                   # Hz, [D] no echo energy from a 750 kHz element -> noise estimate
RX_OFFSET_SIGN   = +1                               # +1: records start EARLIER by rx_offset_s (DESIGN.md 2); calibrate (C.1)
UPSAMPLE         = 8                                # band-limited x8 grid for the fine search
GATE_S           = 13.3e-6                          # s, correlation window T_w (10 cycles) [D]
GATE_SEARCH_S    = 10e-6                            # s, gate-centre search around 2R/c (C.3)
T_SYS_S          = 0.0                              # s, gate offset from 2R/c unless a calibrated value is given
FOCAL_EVENTS     = ("full",)                         # events whose all-element beam has some focal gain (t_sys_est_s)
FOCAL_MIN_RX     = 100                              # receive elements for such a beam to count
THOMAS_HALF_S    = 12e-6                            # s, +-9 mm gate of the Thomas-literal score (C.4)
THOMAS_RHO       = 0.9                              # Thomas 2022 "changed" threshold on max NCC

# ---- tracker (C.3) ------------------------------------------------------------------------
RHO_MIN          = 0.8                              # per-look validity
RHO_KEY          = 0.9                              # below: step from the previous frame and promote it to keyframe
RHO_RESET        = 0.98                             # mean NCC vs home at or above: absolute reset (Bour 2018)
RESET_LOCKOUT_S  = 0.5                              # s, at most one reset per this
PRED_KEY_MAX_S   = T0_S / 4                         # s, predicted shift vs keyframe above which the previous frame is used
SNR_MIN_DB       = 10.0                             # dB, per-look validity
COND_MAX         = 10.0                             # frame invalid above this cond(A_valid)
CHI2_P           = 0.99                             # hop search above this chi2 quantile
CHI2_FAIL_P      = 0.999                            # chi2_fail above this after the hop search
HOP_SECOND_RATIO = 4.0                              # second-best hop chi2 must be >= this x best
SIGMA_FLOOR_S    = 5e-9                             # s, [D] added to the CRLB: jitter the CRLB does not model
MODEL_ERR_FRAC   = 0.05                             # [D] fraction of |tau| added to sigma: look-vector model error (C.3, 3-6 %)
GAP_FACTOR       = 1.5                              # frame gap > this x median period -> missing_event, track lost
DOUBLET_HALF_S   = 0.5 * T0_S                       # s, [D] coarse half-width when the doublet seeds the prediction
BOUR_DISCARD_RHO = 0.80                             # M1-Bour: discard the frame if mean rho vs previous < this
CLIP_COUNTS      = C.ADC_FULL_SCALE                 # |counts| at or above = clipped

# ---- detection scores (C.4) ---------------------------------------------------------------
S1_TOL_S         = 0.18 * T0_S                      # s, +-240 ns (Thomas +-120 ns at 1.5 MHz, scaled)
S1_BOUR_TOL_S    = 1.5 * T0_S                       # s, "full search" variant
MEDOID_MAX       = 300                              # [D] reference frames used for the S1 medoid (evenly subsampled)

# ---- flags --------------------------------------------------------------------------------
FLAG_NVALID, FLAG_COND, FLAG_AMBIG, FLAG_CHI2 = 1, 2, 4, 8
FLAG_MISSING, FLAG_CLIP, FLAG_LOWSNR, FLAG_LOST, FLAG_DISCARD = 16, 32, 64, 128, 256
FLAG_NAMES = {FLAG_NVALID: "n_valid<3", FLAG_COND: "cond>10", FLAG_AMBIG: "ambiguous", FLAG_CHI2: "chi2_fail",
              FLAG_MISSING: "missing_event", FLAG_CLIP: "clip", FLAG_LOWSNR: "low_snr", FLAG_LOST: "lost",
              FLAG_DISCARD: "bour_discard"}


# ======================================================================================
# geometry
# ======================================================================================
def unit_dirs(xyz: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Unit vectors from elements to target point(s).

    :param xyz: element positions, (n, 3) m
    :type xyz: ndarray
    :param target: (3,) or per element (n, 3) m
    :type target: ndarray
    :returns: (n, 3)
    :rtype: ndarray
    """
    v = np.asarray(target, float) - np.asarray(xyz, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tx_vector(ev, el_xyz: np.ndarray, tx_ok: np.ndarray, p: np.ndarray = np.zeros(3)) -> np.ndarray:
    """Mean propagation direction of an event's transmit at p (C.3 "Looks"): mean over usable
    firing elements of the unit vector to the group's focus (or to p if unsteered).

    :param ev: event
    :type ev: array_io.EventSpec
    :param el_xyz: all element positions by devIdx, (n_el, 3) m
    :type el_xyz: ndarray
    :param tx_ok: elements that actually transmit, (n_el,) bool
    :type tx_ok: ndarray
    :param p: tracked point, (3,) m
    :type p: ndarray
    :returns: a_tx, (3,)
    :rtype: ndarray
    """
    vs = []
    for g in ev.tx:
        el = np.asarray(g.elements, int)
        el = el[tx_ok[el]]
        tgt = p if g.focus_m is None else np.asarray(g.focus_m, float)
        vs.append(unit_dirs(el_xyz[el], tgt))
    return np.concatenate(vs).mean(0)


def rx_vector(el_xyz: np.ndarray, rx_els, p: np.ndarray = np.zeros(3)) -> np.ndarray:
    """:param el_xyz: element positions by devIdx, (n_el, 3) m
    :type el_xyz: ndarray
    :param rx_els: receive elements (devIdx)
    :type rx_els: sequence of int
    :param p: tracked point, (3,) m
    :type p: ndarray
    :returns: a_rx, (3,)
    :rtype: ndarray
    """
    return unit_dirs(el_xyz[np.asarray(rx_els, int)], p).mean(0)


def conditioning(rows: np.ndarray) -> dict:
    """Noise amplification of the inversion d = pinv(rows / 2) tau_equiv, in units of the
    along-beam-equivalent sigma (c/2) sigma_tau (SPEC Part B table convention).

    :param rows: look rows L = a_tx + a_rx, (K, 3)
    :type rows: ndarray
    :returns: cond, g (3,) per-axis sigma ratio, |g|
    :rtype: dict
    """
    B = np.asarray(rows, float) / 2.0
    sv = np.linalg.svd(B, compute_uv=False)
    g = np.sqrt(np.diag(np.linalg.inv(B.T @ B)))
    return {"cond": float(sv.max() / sv.min()), "g": g, "g_norm": float(np.linalg.norm(g))}


# ======================================================================================
# looks and modes
# ======================================================================================
@dataclass(frozen=True)
class Look:
    """One look: the beam sum over ``rx`` of the record of event(s) ``evs`` (several = summed,
    the simultaneous-transmit reconstruction), and its model row.

    :ivar evs: event names; more than one = records summed before beamforming
    :ivar rx: receive elements (devIdx)
    :ivar row: L = a_tx + a_rx, (3,) (divide by c for the model row)
    :ivar label: short description
    """
    evs: tuple
    rx: tuple
    row: tuple
    label: str

    @property
    def key(self) -> str:
        return "+".join(self.evs) + ">" + ",".join(map(str, self.rx))


@dataclass
class Mode:
    """A tracking mode: a list of looks and how to process them.

    :ivar name: identifier (e.g. "M2_K8")
    :ivar looks: looks
    :ivar faithful: Pernot 2004 processing (RF-only native grid, previous frame, pinv, no rejection)
    :ivar reset: Bour-style absolute reset to home
    :ivar doublet: seed the prediction with the 10 ms repeat pulses
    :ivar bour_discard: discard frames with mean rho vs previous below BOUR_DISCARD_RHO
    :ivar family: grouping label for reports
    :ivar note: caveat printed with results
    """
    name: str
    looks: list
    faithful: bool = False
    reset: bool = True
    doublet: bool = False
    bour_discard: bool = False
    family: str = ""
    note: str = ""

    @property
    def events(self) -> list:
        """:returns: distinct events the looks use (repeats excluded)
        :rtype: list of str
        """
        out = []
        for lk in self.looks:
            for e in lk.evs:
                if e not in out:
                    out.append(e)
        return out

    @property
    def K(self) -> int:
        return len(self.looks)

    def rows(self) -> np.ndarray:
        return np.array([lk.row for lk in self.looks])


def best_subset(rows_by_k: dict, K: int) -> tuple:
    """Rule for K positions out of the recorded rim clusters: the subset of monostatic rows with
    the smallest noise amplification |g| (SPEC B: K = 3 -> (2, 5, 7) on the current table).

    :param rows_by_k: cluster index -> monostatic row 2 a_k, (3,)
    :type rows_by_k: dict
    :param K: subset size
    :type K: int
    :returns: cluster indices, sorted
    :rtype: tuple of int
    """
    best, best_g = None, np.inf
    for sub in itertools.combinations(sorted(rows_by_k), K):
        try:
            g = conditioning(np.array([rows_by_k[k] for k in sub]))["g_norm"]
        except np.linalg.LinAlgError:
            continue
        if g < best_g - 1e-12:
            best, best_g = sub, g
    return best


def build_modes(events: dict, el_xyz: np.ndarray, tx_ok: np.ndarray, stored: np.ndarray,
                rim_prefix: str = "rim", diag: tuple = (1, 3, 5, 7), repeat_suffix: str = "_rep",
                with_mimo: bool = True) -> tuple[list, dict]:
    """Every mode of SPEC C.3 that the recorded events support.

    Receive sets are the transmit elements of each rim event as recorded (so a cluster that
    skipped a bad element keeps the right geometry), restricted to stored channels; a set
    with fewer than half its elements stored is dropped. Modes whose events are missing are
    skipped; the second return value says why.

    :param events: name -> EventSpec of the phase
    :type events: dict
    :param el_xyz: element positions by devIdx, (n_el, 3) m
    :type el_xyz: ndarray
    :param tx_ok: elements that transmit, (n_el,) bool
    :type tx_ok: ndarray
    :param stored: devIdx of the stored channels, (n_ch,)
    :type stored: ndarray
    :param rim_prefix: rim event name prefix
    :type rim_prefix: str
    :param diag: diagonal cluster indices (faithful 4 x 7 set)
    :type diag: tuple of int
    :param repeat_suffix: suffix of the 10 ms repeat events
    :type repeat_suffix: str
    :param with_mimo: include the all-pairs modes (64 looks for K = 8)
    :type with_mimo: bool
    :returns: (modes, skipped {mode name: reason})
    :rtype: tuple
    """
    st = set(int(e) for e in stored)
    rims = {}
    for name, ev in events.items():
        if name.startswith(rim_prefix) and not name.endswith(repeat_suffix) and name[len(rim_prefix):].isdigit():
            rims[int(name[len(rim_prefix):])] = name
    rx, centre = {}, {}
    for k, name in rims.items():
        els = [int(e) for e in events[name].tx[0].elements]
        keep = [e for e in els if e in st]
        if len(keep) * 2 >= len(els):
            rx[k] = tuple(keep)
        if els[0] in st:
            centre[k] = (els[0],)
    a_rx = {k: rx_vector(el_xyz, v) for k, v in rx.items()}
    a_tx = {k: tx_vector(events[rims[k]], el_xyz, tx_ok) for k in rims}
    skipped: dict = {}

    def mono(k: int, rxset: dict, tag: str) -> Look:
        return Look((rims[k],), rxset[k], tuple(a_tx[k] + rx_vector(el_xyz, rxset[k])), f"rim{k}>{tag}{k}")

    def cross(evname: str, a: np.ndarray, j: int) -> Look:
        return Look((evname,), rx[j], tuple(a + a_rx[j]), f"{evname}>rim{j}")

    modes = []
    dg = [k for k in diag if k in rims and k in rx]
    if len(dg) == len(diag):
        modes.append(Mode("M1_pernot2004", [mono(k, rx, "sum") for k in dg], faithful=True, reset=False,
                          family="faithful", note="RF-only, previous frame, pinv (Pernot 2004)"))
        modes.append(Mode("M1_bour_discard", [mono(k, rx, "sum") for k in dg], faithful=True, reset=False,
                          bour_discard=True, family="faithful", note="M1 + discard mean rho < 0.8 (Bour 2018)"))
        if all(k in centre for k in dg):
            modes.append(Mode("M1b_embc2006", [mono(k, centre, "c") for k in dg], faithful=True, reset=False,
                              family="faithful", note="centre-element receive"))
        m4 = {}
        for k in dg:
            els = [int(e) for e in events[rims[k]].tx[0].elements][:4]
            if all(e in st for e in els):
                m4[k] = tuple(els)
        if len(m4) == len(dg):
            modes.append(Mode("M1m_marquet2011", [mono(k, m4, "4el") for k in dg], faithful=True, reset=False,
                              family="faithful", note="4-element receive (transmit 7, not 4)"))
    else:
        skipped["M1*"] = "diagonal rim events or their receive channels missing"
    mono_rows = {k: 2 * a_rx[k] for k in rims if k in rx}
    for K in (3, 4, 6, 8):
        if len(mono_rows) < K:
            skipped[f"M2_K{K}"] = f"{len(mono_rows)} rim looks available"
            continue
        subs = {"": best_subset(mono_rows, K)}
        if K == 4:
            subs = {"diag": tuple(dg) if len(dg) == 4 else best_subset(mono_rows, 4),
                    "axis": tuple(k for k in (0, 2, 4, 6) if k in mono_rows)}
            if len(subs["axis"]) < 4:
                subs.pop("axis")
        for tag, sub in subs.items():
            looks = [mono(k, rx, "sum") for k in sub]
            modes.append(Mode(f"M2_K{K}{tag}", looks, family="modernised"))
            if K in (4, 8) and (K == 8 or tag == "diag"):
                modes.append(Mode(f"M2_K{K}{tag}_noreset", looks, reset=False, family="modernised"))
    if with_mimo:
        for K, sub in ((4, tuple(dg)), (8, tuple(sorted(rx)))):
            if len(sub) == K and all(k in rims for k in sub):
                looks = [Look((rims[i],), rx[j], tuple(a_tx[i] + a_rx[j]), f"rim{i}>rim{j}") for i in sub for j in sub]
                modes.append(Mode(f"M3_K{K}", looks, family="MIMO"))
            else:
                skipped[f"M3_K{K}"] = "rim events missing"
    allrx = sorted(rx)
    if 1 in rims and len(allrx) >= 4:
        modes.append(Mode("M4_single", [cross(rims[1], a_tx[1], j) for j in allrx], family="single-transmit",
                          note="modernisation, 1 event"))
        if 5 in rims:
            modes.append(Mode("M4b_two", [cross(rims[i], a_tx[i], j) for i in (1, 5) for j in allrx],
                              family="single-transmit", note="modernisation, 2 events"))
    if len(dg) == 4 and all(k in centre for k in dg):
        evs = tuple(rims[k] for k in dg)
        looks = [Look(evs, centre[j], tuple(2 * rx_vector(el_xyz, centre[j])), f"sum(diag)>c{j}") for j in dg]
        modes.append(Mode("M5_bour_synth", looks, family="Bour", note="4 events summed offline; Bour's monostatic model"))
    for evname, fam in (("interrogation", "M6_vpets_reuse"), ("full", "M7_full")):
        if evname in events and len(allrx) >= 4:
            a = tx_vector(events[evname], el_xyz, tx_ok)
            modes.append(Mode(fam, [cross(evname, a, j) for j in allrx], family="bistatic",
                              note="same-data control (SPEC B(iii)); 100 Hz only" if evname == "interrogation"
                              else "full-aperture bistatic B(i)"))
        else:
            skipped[fam] = f"no {evname} event"
    reps = all(rims.get(k, "") + repeat_suffix in events for k in dg) and len(dg) == 4
    if reps:
        for m in list(modes):
            if not m.faithful and any(set(lk.evs) & set(rims[k] for k in dg) for lk in m.looks) \
                    and not m.name.endswith("_noreset"):
                modes.append(Mode(m.name + "_dbl", m.looks, reset=m.reset, doublet=True, family=m.family,
                                  note=(m.note + "; " if m.note else "") + "velocity doublet"))
    else:
        skipped["*_dbl"] = "no repeat pulses"
    return modes, skipped


def full_look(events: dict, el_xyz: np.ndarray, tx_ok: np.ndarray, stored: np.ndarray, name: str = "full"):
    """The Thomas-2022 analogue: full-aperture transmit, beam sum over every stored channel.

    :returns: Look, or None without the event
    :rtype: Look or None
    """
    if name not in events:
        return None
    rx = tuple(int(e) for e in stored)
    return Look((name,), rx, tuple(tx_vector(events[name], el_xyz, tx_ok) + rx_vector(el_xyz, rx)), f"{name}>all")


def doublet_looks(events: dict, el_xyz: np.ndarray, tx_ok: np.ndarray, stored: np.ndarray, diag: tuple = (1, 3, 5, 7),
                  repeat_suffix: str = "_rep") -> list:
    """Pairs (first copy look, repeat look) for the 10 ms velocity doublet: monostatic
    7-element sums of the diagonal clusters.

    :returns: list of (Look, Look); empty if any repeat is missing
    :rtype: list
    """
    st = set(int(e) for e in stored)
    out = []
    for k in diag:
        a, b = f"rim{k}", f"rim{k}{repeat_suffix}"
        if a not in events or b not in events:
            return []
        els = [int(e) for e in events[a].tx[0].elements]
        rx = tuple(e for e in els if e in st)
        if len(rx) * 2 < len(els):
            return []
        row = tuple(tx_vector(events[a], el_xyz, tx_ok) + rx_vector(el_xyz, rx))
        out.append((Look((a,), rx, row, f"rim{k}>sum{k}"), Look((b,), rx, row, f"rim{k}_rep>sum{k}")))
    return out


# ======================================================================================
# beams
# ======================================================================================
def _bandpass_power(fs: float, n: int) -> np.ndarray:
    h = signal.firwin(FIR_TAPS, list(BAND_HZ), pass_zero=False, fs=fs)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    _, H = signal.freqz(h, worN=f, fs=fs)
    return np.abs(H) ** 2


class LookBank:
    """Native-rate beam sums of one phase for a set of looks (see module docstring, step 1).

    :param read: event name -> records accessor supporting ``[a:b]`` -> (m, n_ch, n_s) int16
    :type read: callable
    :param events: name -> EventSpec
    :type events: dict
    :param channels: stored channels
    :type channels: array_io.ChannelMap
    :param looks: looks (any mix of events)
    :type looks: list of Look
    :param n_iter: iterations to read (default: all of the first event)
    :type n_iter: int or None
    :param chunk: iterations per read
    :type chunk: int
    """

    def __init__(self, read, events: dict, channels, looks: list, n_iter: int | None = None, chunk: int = 64) -> None:
        self.events = events
        uniq = {}
        for lk in looks:
            uniq.setdefault(lk.key, lk)
        self.looks = uniq
        ev_names = sorted({e for lk in uniq.values() for e in lk.evs})
        self.beam: dict = {}
        self.clip: dict = {}
        self.noise_var: dict = {}
        self.t_rx0: dict = {}
        self.fs: dict = {}
        row_of = {int(e): i for i, e in enumerate(channels.element)}
        off = RX_OFFSET_SIGN * channels.rx_offset_s()
        per_ev = {}
        for name in ev_names:
            ev = events[name]
            rxsets = sorted({lk.rx for lk in uniq.values() if name in lk.evs})
            S = np.zeros((len(channels), len(rxsets)))
            for j, rs in enumerate(rxsets):
                S[[row_of[e] for e in rs], j] = 1.0
            data = read(name)
            n = len(data) if n_iter is None else n_iter
            ns, fs = ev.n_samples, ev.fs_hz
            f = np.fft.rfftfreq(ns, 1.0 / fs)
            Hp = _bandpass_power(fs, ns)
            ramp = np.exp(2j * np.pi * f[None, :] * off[:, None])            # (n_ch, n_f): advance by off
            nb = max(1, int(round(BASELINE_S * fs)))
            nband = (f >= NOISE_BAND_HZ[0]) & (f <= NOISE_BAND_HZ[1])
            out = np.empty((n, len(rxsets), ns), np.float32)
            clip = np.zeros((n, len(rxsets)), bool)
            nv = []
            for s in range(0, n, chunk):
                w = np.asarray(data[s:min(n, s + chunk)])
                clip[s:s + len(w)] = (np.abs(w.astype(np.int64)) >= CLIP_COUNTS).any(axis=2) @ S > 0
                x = w.astype(np.float64)
                x -= np.median(x[:, :, :nb], axis=2, keepdims=True)
                X = np.fft.rfft(x, axis=2)
                if nband.any():
                    nv.append(np.mean(np.abs(X[:, :, nband]) ** 2, axis=(0, 2)) / ns)   # (n_ch,) per-sample variance
                Y = np.einsum("mcf,cr->mrf", X * Hp[None, None, :] * ramp[None], S)
                out[s:s + len(w)] = np.fft.irfft(Y, ns, axis=2)
            ch_var = np.median(np.array(nv), axis=0) if nv else np.zeros(len(channels))
            gain = float(np.mean(Hp ** 2))
            per_ev[name] = (rxsets, out, clip, {rs: float(gain * ch_var[[row_of[e] for e in rs]].sum()) for rs in rxsets})
            self.t_rx0[name] = ev.rx_start_s - min(g.at_s for g in ev.tx)
            self.fs[name] = fs
        for key, lk in uniq.items():
            parts, cl, nvar = [], [], 0.0
            t0s = {round(self.t_rx0[e] * self.fs[e]) for e in lk.evs}
            if len(t0s) != 1:
                raise ValueError(f"{key}: summed events have different receive starts re fire")
            for e in lk.evs:
                rxsets, out, clip, nv = per_ev[e]
                j = rxsets.index(lk.rx)
                parts.append(out[:, j])
                cl.append(clip[:, j])
                nvar += nv[lk.rx]
            m = min(len(p) for p in parts)
            self.beam[key] = np.sum([p[:m] for p in parts], axis=0, dtype=np.float64).astype(np.float32)
            self.clip[key] = np.any([c[:m] for c in cl], axis=0)
            self.noise_var[key] = nvar
        self.n = min((len(b) for b in self.beam.values()), default=0)

    def look_fs(self, lk: Look) -> float:
        return self.fs[lk.evs[0]]

    def look_t0(self, lk: Look) -> float:
        """:returns: time of native sample 0 after the fire, s
        :rtype: float
        """
        return self.t_rx0[lk.evs[0]]


def analytic_up(x: np.ndarray, up: int = UPSAMPLE) -> np.ndarray:
    """Band-limited upsampling to an analytic signal: real part = RF, abs = envelope.

    :param x: native beams, (..., n) real
    :type x: ndarray
    :param up: factor
    :type up: int
    :returns: (..., up * n) complex
    :rtype: ndarray
    """
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    Z = np.zeros(x.shape[:-1] + (up * n,), np.complex128)
    nf = X.shape[-1]
    Z[..., 0] = X[..., 0]
    Z[..., 1:nf] = 2 * X[..., 1:nf]
    if n % 2 == 0:
        Z[..., nf - 1] = X[..., nf - 1]
    return np.fft.ifft(Z, axis=-1) * up


# ======================================================================================
# calibration from the reference phase
# ======================================================================================
@dataclass
class LookCal:
    """Per-look gate and noise figures from the reference phase.

    :ivar i0_up: gate start on the upsampled grid
    :ivar L_up: gate length on the upsampled grid
    :ivar i0_nat: gate start on the native grid
    :ivar L_nat: gate length on the native grid
    :ivar t_gate_s: gate centre after the fire, s
    :ivar noise_var: beam noise variance per native sample
    :ivar snr: median gate amplitude SNR over reference frames (linear)
    """
    i0_up: int
    L_up: int
    i0_nat: int
    L_nat: int
    t_gate_s: float
    noise_var: float
    snr: float


@dataclass
class PhaseCal:
    """:ivar looks: key -> LookCal
    :ivar t_sys_s: common gate offset from 2R/c, s
    :ivar bandwidth: -6 dB fractional bandwidth of the reference echoes
    :ivar c: sound speed, m/s
    :ivar t_sys_est_s: argmax-of-envelope estimate of t_sys (diagnostic only, see module docstring)
    """
    looks: dict
    t_sys_s: float
    bandwidth: float
    c: float
    t_sys_est_s: float = np.nan


def calibrate(bank: LookBank, c: float, gate_s: float = GATE_S, ref_frames: np.ndarray | None = None,
              t_sys_s: float | None = None, R_m: float = C.ARRAY_RADIUS_M) -> PhaseCal:
    """Gate centres, noise, SNR and bandwidth from reference-phase beams (C.3 "Gate centre").

    :param bank: reference-phase beams
    :type bank: LookBank
    :param c: sound speed, m/s
    :type c: float
    :param gate_s: correlation window, s
    :type gate_s: float
    :param ref_frames: frames to use (default all)
    :type ref_frames: ndarray or None
    :param t_sys_s: calibrated common offset (None: T_SYS_S)
    :type t_sys_s: float or None
    :param R_m: array radius, m
    :type R_m: float
    :returns: calibration
    :rtype: PhaseCal
    """
    sel = np.arange(bank.n) if ref_frames is None else np.asarray(ref_frames, int)
    t_nom = 2 * R_m / c
    offs, focal_offs, envs, specs = [], [], {}, []
    for key, lk in bank.looks.items():
        fs, t0 = bank.look_fs(lk), bank.look_t0(lk)
        b = bank.beam[key][sel].astype(np.float64)
        env = np.abs(signal.hilbert(b, axis=1)).mean(0)
        k = max(1, int(round(gate_s * fs)))
        sm = np.convolve(env ** 2, np.ones(k) / k, mode="same")
        tt = t0 + np.arange(len(env)) / fs
        win = np.abs(tt - t_nom) <= GATE_SEARCH_S
        if win.any():
            offs.append(tt[win][np.argmax(sm[win])] - t_nom)
            if len(lk.rx) >= FOCAL_MIN_RX and any(e in FOCAL_EVENTS for e in lk.evs):
                focal_offs.append(offs[-1])
        envs[key] = (b, fs, t0)
        specs.append(np.mean(np.abs(np.fft.rfft(b, axis=1)) ** 2, axis=0) / (len(lk.rx) * len(lk.evs)))
    t_sys = T_SYS_S if t_sys_s is None else float(t_sys_s)
    t_est = float(np.median(focal_offs)) if focal_offs else (float(np.median(offs)) if offs else np.nan)
    looks = {}
    for key, (b, fs, t0) in envs.items():
        tg = t_nom + t_sys
        L_nat = int(round(gate_s * fs))
        i0_nat = int(round((tg - gate_s / 2 - t0) * fs))
        i0_nat = int(np.clip(i0_nat, 0, b.shape[1] - L_nat))
        pg = np.mean(b[:, i0_nat:i0_nat + L_nat] ** 2, axis=1)
        nv = max(bank.noise_var[key], 1e-30)
        snr = float(np.median(np.sqrt(np.maximum(pg - nv, 1e-30) / nv)))
        looks[key] = LookCal(i0_nat * UPSAMPLE, L_nat * UPSAMPLE, i0_nat, L_nat, tg, nv, snr)
    B = 0.5
    if specs:
        fs0 = next(iter(envs.values()))[1]
        P = np.mean([s for s in specs if len(s) == len(specs[0])], axis=0)
        f = np.fft.rfftfreq(2 * (len(P) - 1), 1.0 / fs0)
        above = np.flatnonzero(P >= P.max() / 4)
        if len(above) > 1:
            fc = f[np.argmax(P)]
            B = float((f[above[-1]] - f[above[0]]) / max(fc, 1.0))
    return PhaseCal(looks, t_sys, B, c, t_est)


# ======================================================================================
# shift estimation
# ======================================================================================
def _norm_win(x: np.ndarray, i0: int, L: int) -> np.ndarray:
    r = x[i0:i0 + L] - x[i0:i0 + L].mean()
    return r / (np.linalg.norm(r) + 1e-30)


def ncc_curve(rwin: np.ndarray, cur: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """NCC of a normalised reference window against windows of ``cur`` starting at ``starts``.

    :param rwin: zero-mean unit-norm reference window, (L,)
    :type rwin: ndarray
    :param cur: current signal, (n,)
    :type cur: ndarray
    :param starts: window start indices, (m,)
    :type starts: ndarray
    :returns: (m,)
    :rtype: ndarray
    """
    W = sliding_window_view(cur, len(rwin))[starts]
    W = W - W.mean(axis=1, keepdims=True)
    return (W @ rwin) / (np.linalg.norm(W, axis=1) + 1e-30)


def _parabola(y: np.ndarray, j: int) -> float:
    if j <= 0 or j >= len(y) - 1:
        return 0.0
    den = y[j - 1] - 2 * y[j] + y[j + 1]
    return 0.0 if den >= 0 else float(np.clip(0.5 * (y[j - 1] - y[j + 1]) / den, -0.5, 0.5))


def shift_cf(ref: np.ndarray, cur: np.ndarray, i0: int, L: int, fs_up: float, pred_s: float, half_s: float) -> dict:
    """Coarse envelope NCC around the prediction, then RF NCC within T0/2 of it, parabolic
    peak (C.3 shift estimation steps 1-4).

    :param ref: reference analytic signal on the upsampled grid, (n,) complex
    :type ref: ndarray
    :param cur: current analytic signal, (n,) complex
    :type cur: ndarray
    :param i0: gate start in ``ref``
    :type i0: int
    :param L: gate length
    :type L: int
    :param fs_up: upsampled rate, Hz
    :type fs_up: float
    :param pred_s: predicted delay of cur vs ref, s
    :type pred_s: float
    :param half_s: coarse search half-width, s
    :type half_s: float
    :returns: tau (s), rho, rho_env, edge, gap (s); tau NaN if no lag fits in the record
    :rtype: dict
    """
    n = len(cur)
    lo_ok, hi_ok = -i0, n - L - i0
    lo = max(lo_ok, int(np.floor((pred_s - half_s) * fs_up)))
    hi = min(hi_ok, int(np.ceil((pred_s + half_s) * fs_up)))
    if hi < lo:
        return {"tau": np.nan, "rho": 0.0, "rho_env": 0.0, "edge": True, "gap": np.inf}
    cl = np.arange(lo, hi + 1)
    rc = ncc_curve(_norm_win(np.abs(ref), i0, L), np.abs(cur), i0 + cl)
    jc = int(np.argmax(rc))
    l0 = int(cl[jc])
    h = int(round(T0_S / 2 * fs_up))
    fl = np.arange(max(lo_ok, l0 - h), min(hi_ok, l0 + h) + 1)
    rf = ncc_curve(_norm_win(ref.real, i0, L), cur.real, i0 + fl)
    j = int(np.argmax(rf))
    edge = (jc in (0, len(cl) - 1) and len(cl) > 2) or j in (0, len(rf) - 1)
    lag = fl[j] + _parabola(rf, j)
    return {"tau": lag / fs_up, "rho": float(rf[j]), "rho_env": float(rc[jc]), "edge": bool(edge),
            "gap": abs(lag - l0) / fs_up}


def shift_rf_native(ref: np.ndarray, cur: np.ndarray, i0: int, L: int, fs: float, half_s: float = 1.5 * T0_S) -> dict:
    """Faithful estimator: RF NCC on the native grid within +-half_s of zero, parabolic peak
    (no interpolation is stated in Pernot 2004/Marquet 2011/Bour 2018; C.3 step 5).

    :returns: tau (s), rho, edge
    :rtype: dict
    """
    n = len(cur)
    h = int(round(half_s * fs))
    fl = np.arange(max(-i0, -h), min(n - L - i0, h) + 1)
    rf = ncc_curve(_norm_win(ref, i0, L), cur, i0 + fl)
    j = int(np.argmax(rf))
    return {"tau": (fl[j] + _parabola(rf, j)) / fs, "rho": float(rf[j]), "edge": j in (0, len(rf) - 1)}


def max_ncc(ref: np.ndarray, cur: np.ndarray, i0: int, L: int, fs_up: float, tol_s: float) -> float:
    """max over |lag| <= tol_s of the RF NCC (one look of S1).

    :returns: max NCC
    :rtype: float
    """
    h = int(round(tol_s * fs_up))
    lags = np.arange(max(-h, -i0), min(h, len(cur) - L - i0) + 1)
    return float(ncc_curve(_norm_win(ref, i0, L), cur, i0 + lags).max())


def crlb_sigma(rho: np.ndarray, snr: np.ndarray, Tw: float, f0: float, B: float) -> np.ndarray:
    """Walker-Trahey lower bound on the delay jitter (C.3 "Inversion").

    :param rho: correlation, (K,)
    :type rho: ndarray
    :param snr: amplitude SNR (linear), (K,)
    :type snr: ndarray
    :param Tw: window, s
    :type Tw: float
    :param f0: centre frequency, Hz
    :type f0: float
    :param B: fractional bandwidth
    :type B: float
    :returns: sigma, (K,) s
    :rtype: ndarray
    """
    rho = np.clip(rho, 0.5, 0.9999)
    snr = np.maximum(snr, 1e-3)
    return np.sqrt(3 / (2 * f0 ** 3 * np.pi ** 2 * Tw * (B ** 3 + 12 * B)) * ((1 / rho ** 2) * (1 + 1 / snr ** 2) ** 2 - 1))


def wls(A: np.ndarray, tau: np.ndarray, w: np.ndarray) -> tuple:
    """:param A: rows L/c, (K, 3) s/m
    :type A: ndarray
    :param tau: delays, (K,) s
    :type tau: ndarray
    :param w: weights 1/sigma^2, (K,)
    :type w: ndarray
    :returns: d (3,) m, Cov (3, 3) m^2 (scaled by max(1, chi2/dof)), chi2
    :rtype: tuple
    """
    M = np.linalg.inv(A.T @ (w[:, None] * A))
    d = M @ A.T @ (w * tau)
    chi2 = float(np.sum(w * (tau - A @ d) ** 2))
    dof = max(len(tau) - 3, 1)
    return d, M * max(1.0, chi2 / dof), chi2


def hop_search(A: np.ndarray, tau: np.ndarray, w: np.ndarray, chi2_lim: float, max_hops: int = 2) -> tuple:
    """Integer-cycle consistency (C.3): tau' = tau - n T0 with n in {-1, 0, 1}^K, at most
    ``max_hops`` non-zero; minimum chi2, accepted only if below chi2_lim and the runner-up is
    >= HOP_SECOND_RATIO x worse. Vectorised: residual = P (tau - n T0), P = W^1/2 (I - A M).

    :returns: (n (K,) or None, chi2_best, chi2_second)
    :rtype: tuple
    """
    K = len(tau)
    sw = np.sqrt(w)
    M = np.linalg.inv(A.T @ (w[:, None] * A)) @ A.T * w[None, :]
    P = sw[:, None] * (np.eye(K) - A @ M)
    r0 = P @ tau
    cands = [np.zeros(K)]
    for k in range(1, max_hops + 1):
        for pos in itertools.combinations(range(K), k):
            for sg in itertools.product((-1.0, 1.0), repeat=k):
                n = np.zeros(K)
                n[list(pos)] = sg
                cands.append(n)
    N = np.array(cands)
    R = r0[None, :] - T0_S * (N @ P.T)
    chi = np.einsum("ij,ij->i", R, R)
    o = np.argsort(chi)
    best, second = float(chi[o[0]]), float(chi[o[1]]) if len(o) > 1 else np.inf
    ok = best < chi2_lim and second >= HOP_SECOND_RATIO * max(best, 1e-12)
    return (N[o[0]] if ok else None), best, second


# ======================================================================================
# tracking
# ======================================================================================
@dataclass
class TrackResult:
    """Per frame of one mode (C.8).

    :ivar t: frame time (mean fire time of the mode's events), (n,) s
    :ivar D: displacement since the first frame, (n, 3) m
    :ivar cov: (n, 3, 3) m^2
    :ivar chi2: (n,)
    :ivar tau: per-look delay vs the reference used, (n, K) s
    :ivar rho: per-look peak NCC, (n, K)
    :ivar valid: per-look validity, (n, K)
    :ivar flags: FLAG_* bits, (n,)
    :ivar used: "key", "prev", "home" or "" per frame
    :ivar t_comp: compute time per frame, (n,) s
    """
    t: np.ndarray
    D: np.ndarray
    cov: np.ndarray
    chi2: np.ndarray
    tau: np.ndarray
    rho: np.ndarray
    valid: np.ndarray
    flags: np.ndarray
    used: np.ndarray
    t_comp: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def failed(self) -> np.ndarray:
        return self.flags != 0


def doublet_velocity(bank: LookBank, cal: PhaseCal, pairs: list, t_main: dict, t_rep: dict) -> np.ndarray:
    """Velocity from the 10 ms repeats: per diagonal look, delay of the repeat vs its first copy
    (RF NCC within T0/2 of zero: unambiguous below ~60 mm/s along-beam), over the time
    between them, then WLS. NaN where fewer than 3 looks are valid.

    :param bank: beams holding both copies
    :type bank: LookBank
    :param cal: calibration (gates)
    :type cal: PhaseCal
    :param pairs: from doublet_looks
    :type pairs: list
    :param t_main: event name -> (n,) fire times, s
    :type t_main: dict
    :param t_rep: same for repeats
    :type t_rep: dict
    :returns: v, (n, 3) m/s
    :rtype: ndarray
    """
    n = bank.n
    K = len(pairs)
    A = np.array([lk.row for lk, _ in pairs]) / cal.c
    v = np.full((n, 3), np.nan)
    fs = bank.look_fs(pairs[0][0]) * UPSAMPLE
    for i in range(n):
        rates, wts, ok = np.zeros(K), np.zeros(K), np.zeros(K, bool)
        a = analytic_up(np.array([bank.beam[lk.key][i] for lk, _ in pairs]))
        b = analytic_up(np.array([bank.beam[rk.key][i] for _, rk in pairs]))
        for k, (lk, rk) in enumerate(pairs):
            lc = cal.looks[lk.key]
            r = shift_cf(a[k], b[k], lc.i0_up, lc.L_up, fs, 0.0, T0_S / 2)
            dt = t_rep[rk.evs[0]][i] - t_main[lk.evs[0]][i]
            ok[k] = np.isfinite(r["tau"]) and r["rho"] >= RHO_MIN and dt > 0
            if ok[k]:
                sig = np.hypot(crlb_sigma(np.array([r["rho"]]), np.array([lc.snr]), GATE_S, F0_HZ, cal.bandwidth)[0],
                               SIGMA_FLOOR_S)
                rates[k], wts[k] = r["tau"] / dt, (dt / sig) ** 2
        if ok.sum() >= 3:
            v[i] = wls(A[ok], rates[ok], wts[ok])[0]
    return v


def track(bank: LookBank, cal: PhaseCal, mode: Mode, t: np.ndarray, v_doublet: np.ndarray | None = None,
          gap_period_s: float | None = None) -> TrackResult:
    """Run one mode over one phase (C.3 driver; SPEC C.7 pseudocode with the flags of C.3).

    :param bank: beams of the phase (must hold the mode's looks)
    :type bank: LookBank
    :param cal: calibration from the reference phase (keys must match)
    :type cal: PhaseCal
    :param mode: mode
    :type mode: Mode
    :param t: frame times, (n,) s
    :type t: ndarray
    :param v_doublet: doublet velocity per frame (mode.doublet), (n, 3) m/s
    :type v_doublet: ndarray or None
    :param gap_period_s: nominal frame period for the missing-event test (default median diff)
    :type gap_period_s: float or None
    :returns: result
    :rtype: TrackResult
    """
    looks = mode.looks
    K = len(looks)
    n = min(bank.n, len(t))
    c = cal.c
    A = mode.rows() / c
    lc = [cal.looks[lk.key] for lk in looks]
    fs = bank.look_fs(looks[0])
    fs_up = fs * UPSAMPLE
    snr = np.array([x.snr for x in lc])
    low_snr = 20 * np.log10(np.maximum(snr, 1e-9)) < SNR_MIN_DB
    chi_lim = {k: stats.chi2.ppf(CHI2_P, max(k - 3, 1)) for k in range(K + 1)}
    chi_fail = {k: stats.chi2.ppf(CHI2_FAIL_P, max(k - 3, 1)) for k in range(K + 1)}
    D = np.zeros((n, 3))
    cov = np.zeros((n, 3, 3))
    chi2 = np.zeros(n)
    TAU = np.full((n, K), np.nan)
    RHO = np.zeros((n, K))
    VAL = np.zeros((n, K), bool)
    flags = np.zeros(n, np.int32)
    used = np.empty(n, object)
    used[:] = ""
    tcomp = np.zeros(n)
    per = gap_period_s or (float(np.median(np.diff(t[:n]))) if n > 1 else 1.0)
    clip = np.array([bank.clip[lk.key][:n] for lk in looks]).T              # (n, K)

    def frame(i: int):
        nat = np.array([bank.beam[lk.key][i] for lk in looks], np.float64)
        return nat, (None if mode.faithful else analytic_up(nat))

    def estimate(ref, cur, i, pred_disp, narrow=False):
        """-> (d, cov, chi2, tau, rho, valid, flag)"""
        if mode.faithful:
            rs = [shift_rf_native(ref[0][k], cur[0][k], lc[k].i0_nat, lc[k].L_nat, fs) for k in range(K)]
            tau = np.array([r["tau"] for r in rs])
            rho = np.array([r["rho"] for r in rs])
            if mode.bour_discard and rho.mean() < BOUR_DISCARD_RHO:
                return None, None, 0.0, tau, rho, np.zeros(K, bool), FLAG_DISCARD
            d = np.linalg.pinv(A) @ tau
            res = tau - A @ d
            return d, np.zeros((3, 3)), float(res @ res), tau, rho, np.ones(K, bool), 0
        pred = A @ pred_disp
        half = np.full(K, DOUBLET_HALF_S) if narrow else np.abs(pred) + 1.5 * T0_S
        rs = [shift_cf(ref[1][k], cur[1][k], lc[k].i0_up, lc[k].L_up, fs_up, pred[k], half[k]) for k in range(K)]
        tau = np.array([r["tau"] for r in rs])
        rho = np.array([r["rho"] for r in rs])
        valid = (np.isfinite(tau) & (rho >= RHO_MIN) & ~np.array([r["edge"] for r in rs])
                 & (np.array([r["gap"] for r in rs]) <= T0_S / 2) & ~low_snr & ~clip[i])
        fl = 0
        if clip[i].any() and valid.sum() < 3:
            fl |= FLAG_CLIP
        if low_snr.any() and valid.sum() < 3:
            fl |= FLAG_LOWSNR
        if valid.sum() < 3:
            return None, None, 0.0, tau, rho, valid, fl | FLAG_NVALID
        Av = A[valid]
        sv = np.linalg.svd(Av * c, compute_uv=False)
        if sv.max() / sv.min() > COND_MAX:
            return None, None, 0.0, tau, rho, valid, fl | FLAG_COND
        sig = np.sqrt(crlb_sigma(rho[valid], snr[valid], GATE_S, F0_HZ, cal.bandwidth) ** 2 + SIGMA_FLOOR_S ** 2
                      + (MODEL_ERR_FRAC * tau[valid]) ** 2)
        w = 1.0 / sig ** 2
        tv = tau[valid]
        d, cv, ch = wls(Av, tv, w)
        kv = int(valid.sum())
        if ch > chi_lim[kv] and kv >= 4:
            hop, best, _ = hop_search(Av, tv, w, chi_lim[kv])
            if hop is not None:
                tv = tv - hop * T0_S
                d, cv, ch = wls(Av, tv, w)
                tau = tau.copy()
                tau[valid] = tv
            elif best > chi_fail[kv]:
                return None, None, ch, tau, rho, valid, fl | FLAG_CHI2
            else:
                return None, None, ch, tau, rho, valid, fl | FLAG_AMBIG
        return d, cv, ch, tau, rho, valid, 0

    # Dint: internal state; a failed frame coasts on the prediction there but REPORTS the previous D (C.3 flags).
    home = key = prev = frame(0)
    Dint = np.zeros((n, 3))
    Dkey = np.zeros(3)
    v = np.zeros(3)
    last_reset = -np.inf
    lost = False
    used[0] = "home"
    for i in range(1, n):
        t0c = time.perf_counter()
        cur = frame(i)
        dt = t[i] - t[i - 1]
        vstep, narrow = v * dt, False
        if mode.doublet and v_doublet is not None:
            vv = v_doublet[[i - 1, i]]
            ok = np.isfinite(vv).all(axis=1)
            if ok.any():
                vstep, narrow = vv[ok].mean(0) * dt, True
        if dt > GAP_FACTOR * per:
            flags[i] |= FLAG_MISSING
            lost = True
        out = None
        if mode.faithful:
            if not lost:
                d, cv, ch, tau, rho, valid, fl = estimate(prev, cur, i, None)
                TAU[i], RHO[i], VAL[i] = tau, rho, valid
                if d is not None:
                    Dint[i], chi2[i], used[i] = Dint[i - 1] + d, ch, "prev"
                    out = d
                flags[i] |= fl
            if out is None:
                Dint[i] = Dint[i - 1]
                flags[i] |= FLAG_LOST if lost else 0
            D[i] = Dint[i] if out is not None else D[i - 1]
            prev = cur
            tcomp[i] = time.perf_counter() - t0c
            continue
        if not lost:
            pk = A @ (Dint[i - 1] + vstep - Dkey)
            d = None
            if np.all(np.abs(pk) <= PRED_KEY_MAX_S):
                d, cv, ch, tau, rho, valid, fl = estimate(key, cur, i, Dint[i - 1] + vstep - Dkey, narrow)
            if d is not None and rho[valid].min() >= RHO_KEY:
                Dint[i], cov[i], chi2[i], used[i] = Dkey + d, cv, ch, "key"
                out = d
            else:
                d, cv, ch, tau, rho, valid, fl = estimate(prev, cur, i, vstep, narrow)
                if d is not None:
                    Dint[i], cov[i], chi2[i], used[i] = Dint[i - 1] + d, cv, ch, "prev"
                    key, Dkey = cur, Dint[i].copy()
                    out = d
                else:
                    flags[i] |= fl
            TAU[i], RHO[i], VAL[i] = tau, rho, valid
        if out is None:
            Dint[i] = Dint[i - 1] + (0.0 if lost else vstep)
        if mode.reset and t[i] - last_reset > RESET_LOCKOUT_S:
            sh = np.abs(A @ Dint[i])
            rh = np.mean([max_ncc(home[1][k].real, cur[1][k].real, lc[k].i0_up, lc[k].L_up, fs_up,
                                  1.5 * T0_S + sh[k]) for k in range(K)])
            if rh >= RHO_RESET:
                d, cv, ch, tau, rho, valid, fl = estimate(home, cur, i, Dint[i])
                if d is not None:
                    Dint[i], cov[i], chi2[i], used[i] = d, cv, ch, "home"
                    key, Dkey, last_reset = home, np.zeros(3), t[i]
                    TAU[i], RHO[i], VAL[i] = tau, rho, valid
                    out, lost = d, False
                    flags[i] = 0
        if out is None:
            D[i] = D[i - 1]
            if lost:
                flags[i] |= FLAG_LOST
            elif flags[i] == 0:
                flags[i] |= FLAG_NVALID
        else:
            D[i] = Dint[i]
            v = (Dint[i] - Dint[i - 1]) / dt
        prev = cur
        tcomp[i] = time.perf_counter() - t0c
    return TrackResult(t[:n], D, cov, chi2, TAU, RHO, VAL, flags, used, tcomp,
                       {"mode": mode.name, "K": K, "faithful": mode.faithful, "reset": mode.reset,
                        "doublet": mode.doublet, "cond": conditioning(mode.rows())})


# ======================================================================================
# detection-only scores (C.4)
# ======================================================================================
def gate_windows(bank: LookBank, cal: PhaseCal, looks: list, frames: np.ndarray, half_s: float | None = None) -> list:
    """Upsampled RF of the given looks and frames plus each look's gate.

    :returns: per look (rf (m, n_up), i0, L)
    :rtype: list
    """
    out = []
    for lk in looks:
        lc = cal.looks[lk.key]
        rf = analytic_up(bank.beam[lk.key][frames]).real
        if half_s is None:
            i0, L = lc.i0_up, lc.L_up
        else:
            fs_up = bank.look_fs(lk) * UPSAMPLE
            ctr = lc.i0_up + lc.L_up // 2
            L = int(round(2 * half_s * fs_up))
            i0 = int(np.clip(ctr - L // 2, 0, rf.shape[1] - L))
        out.append((rf, i0, L))
    return out


def _lag_windows(rf: np.ndarray, i0: int, L: int, lags: np.ndarray) -> np.ndarray:
    """(m, n_lag, L) zero-mean unit-norm windows."""
    W = sliding_window_view(rf, L, axis=1)[:, i0 + lags]
    W = W - W.mean(axis=2, keepdims=True)
    return W / (np.linalg.norm(W, axis=2, keepdims=True) + 1e-30)


def s1_matrix(win_a: list, win_b: list, tol_s: float, fs_up: float) -> np.ndarray:
    """Pooled S1 = 1 - mean over looks of max_{|lag| <= tol} NCC, for every pair (a, b):
    a is the reference (gate fixed), b is shifted.

    :param win_a: gate_windows of the reference frames
    :type win_a: list
    :param win_b: gate_windows of the current frames
    :type win_b: list
    :param tol_s: lag tolerance, s
    :type tol_s: float
    :param fs_up: upsampled rate, Hz
    :type fs_up: float
    :returns: (m_a, m_b)
    :rtype: ndarray
    """
    acc = 0.0
    h = int(round(tol_s * fs_up))
    for (ra, i0, L), (rb, _, _) in zip(win_a, win_b):
        lags = np.arange(max(-h, -i0), min(h, rb.shape[1] - L - i0) + 1)
        A0 = _lag_windows(ra, i0, L, np.array([0]))[:, 0]                  # (ma, L)
        Wb = _lag_windows(rb, i0, L, lags)                                   # (mb, nl, L)
        acc = acc + np.einsum("al,bkl->abk", A0, Wb).max(axis=2)
    return 1.0 - acc / len(win_a)


def s1_reference(bank_ref: LookBank, cal: PhaseCal, looks: list, tol_s: float, max_frames: int = MEDOID_MAX,
                 half_s: float | None = None) -> int:
    """Medoid of the reference phase under S1's own distance (C.4; VPETS rule), on at most
    ``max_frames`` evenly spaced frames [D].

    :returns: frame index in the reference phase
    :rtype: int
    """
    idx = np.unique(np.linspace(0, bank_ref.n - 1, min(bank_ref.n, max_frames)).round().astype(int))
    w = gate_windows(bank_ref, cal, looks, idx, half_s)
    fs_up = bank_ref.look_fs(looks[0]) * UPSAMPLE
    Dm = s1_matrix(w, w, tol_s, fs_up)
    Dm = 0.5 * (Dm + Dm.T)
    return int(idx[np.argmin(Dm.sum(axis=1))])


def s1_scores(bank_ref: LookBank, ref_frame: int, bank: LookBank, cal: PhaseCal, looks: list, tol_s: float,
              half_s: float | None = None, chunk: int = 256) -> np.ndarray:
    """S1 of every frame of ``bank`` against reference frame ``ref_frame`` of ``bank_ref``.

    :returns: (n,) in [0, 2]
    :rtype: ndarray
    """
    wa = gate_windows(bank_ref, cal, looks, np.array([ref_frame]), half_s)
    fs_up = bank.look_fs(looks[0]) * UPSAMPLE
    out = np.empty(bank.n)
    for s in range(0, bank.n, chunk):
        fr = np.arange(s, min(bank.n, s + chunk))
        out[fr] = s1_matrix(wa, gate_windows(bank, cal, looks, fr, half_s), tol_s, fs_up)[0]
    return out


def s2_scores(bank_ref: LookBank, ref_frame: int, bank: LookBank, cal: PhaseCal, looks: list) -> tuple:
    """S2 (C.4): RMS over looks of the along-beam-equivalent accumulated shift (c/2) tau_acc,
    each look tracked by its own keyframe chain (no inversion) starting at the reference.
    NaN where a look lost its chain (scored as "moved").

    :returns: (S2 (n,) m, tau_acc (n, K) s)
    :rtype: tuple
    """
    K = len(looks)
    fs_up = bank.look_fs(looks[0]) * UPSAMPLE
    lc = [cal.looks[lk.key] for lk in looks]
    ref = analytic_up(np.array([bank_ref.beam[lk.key][ref_frame] for lk in looks]))
    key = ref.copy()
    tkey = np.zeros(K)
    acc = np.full((bank.n, K), np.nan)
    prev, tprev, vel = None, np.zeros(K), np.zeros(K)
    alive = np.ones(K, bool)
    for i in range(bank.n):
        cur = analytic_up(np.array([bank.beam[lk.key][i] for lk in looks]))
        for k in range(K):
            if not alive[k]:
                continue
            p = tprev[k] + vel[k] - tkey[k]
            r = shift_cf(key[k], cur[k], lc[k].i0_up, lc[k].L_up, fs_up, p, abs(p) + 1.5 * T0_S)
            if np.isfinite(r["tau"]) and r["rho"] >= RHO_KEY and not r["edge"]:
                acc[i, k] = tkey[k] + r["tau"]
            elif prev is not None:
                r = shift_cf(prev[k], cur[k], lc[k].i0_up, lc[k].L_up, fs_up, vel[k], abs(vel[k]) + 1.5 * T0_S)
                if np.isfinite(r["tau"]) and r["rho"] >= RHO_MIN and not r["edge"]:
                    acc[i, k] = tprev[k] + r["tau"]
                    key[k], tkey[k] = cur[k], acc[i, k]
            if not np.isfinite(acc[i, k]):
                alive[k] = False
                continue
            vel[k] = acc[i, k] - tprev[k] if prev is not None else 0.0
            tprev[k] = acc[i, k]
        prev = cur
    s2 = np.sqrt(np.mean((cal.c / 2 * acc) ** 2, axis=1))
    return s2, acc


# ======================================================================================
# latency model (C.5)
# ======================================================================================
def latency(fire_t_s: dict, events: list, gate_end_s, n_ch: int = 238, n_s: int = 400,
            link_bytes_s: float = C.BULK_RATE_BYTES_S, n_ch_rt: int | None = None,
            t_comp_s: float = 0.0, t_update_s: float = 0.0) -> dict:
    """Acquisition latency of one estimate and a hypothetical real-time latency (C.5).

    L_acq = last (fire + gate end) - first fire; L_rt = L_acq + transfer + t_comp + t_update,
    transfer = n_events x n_ch_rt x n_s x 2 B / link rate (n_ch_rt = 7 for restricted receive).

    :param fire_t_s: event name -> fire offset within the iteration, s
    :type fire_t_s: dict
    :param events: events of one estimate
    :type events: list of str
    :param gate_end_s: receive-window end after the fire, s (one value, or event name -> value)
    :type gate_end_s: float or dict
    :param n_ch: channels per event in the stored data
    :type n_ch: int
    :param n_s: samples per record
    :type n_s: int
    :param link_bytes_s: link rate, B/s
    :type link_bytes_s: float
    :param n_ch_rt: channels for the real-time estimate (default n_ch)
    :type n_ch_rt: int or None
    :param t_comp_s: measured compute per estimate, s
    :type t_comp_s: float
    :param t_update_s: steering update, s
    :type t_update_s: float
    :returns: n_events, L_acq_s, transfer_s, L_rt_s, bytes
    :rtype: dict
    """
    ge = (lambda e: gate_end_s[e]) if isinstance(gate_end_s, dict) else (lambda e: float(gate_end_s))
    ts = np.array([fire_t_s[e] for e in events])
    ends = np.array([fire_t_s[e] + ge(e) for e in events])
    L = float(ends.max() - ts.min())
    nb = len(events) * (n_ch_rt or n_ch) * n_s * 2
    tr = nb / link_bytes_s
    return {"n_events": len(events), "L_acq_s": L, "transfer_s": tr, "L_rt_s": L + tr + t_comp_s + t_update_s,
            "bytes": len(events) * n_ch * n_s * 2}


# ======================================================================================
# end-to-end cost per decision / estimate (decisions REVISION 2)
# ======================================================================================
LINK_BYTES_S      = C.BULK_RATE_BYTES_S              # B/s, board -> host throughput assumed (after_loop bulk, liver bench)
LIVE_RESULT_BYTES_PER_BOARD = 10 * 4                 # B, board_val array f[0..9] float32 per board (DESIGN.md 10)
LIVE_RESULT_BYTES_PER_CH = 4                         # B, ch_vals float32 per channel


def readout_cost(method: str, n_events: int, L_acq_s: float, bytes_per_estimate: float, t_comp_s: float,
                 min_bytes_board_side: float, prf_hz: float | None = None,
                 link_bytes_s: float = LINK_BYTES_S, overhead_s: float = 0.0) -> dict:
    """End-to-end cost of one decision (classifier) or estimate (tracker).

    The readout term is a property of THIS implementation: the classifier runs on the boards
    (live mode) and returns numbers; speckle tracking as implemented here needs raw RF of the
    sub-aperture channels over the gate on the host. A board-side correlator would remove
    most of that; ``min_bytes_board_side`` is the data such an implementation would still
    have to move per estimate (per look: per-board partial beam sums over the gate plus search
    margin if the beams span boards and are combined off-board; or ~8 B (tau, rho) per look if
    the whole correlator ran where the beam is formed).

    :param method: label
    :type method: str
    :param n_events: transmit events per estimate
    :type n_events: int
    :param L_acq_s: first fire -> last gate end, s
    :type L_acq_s: float
    :param bytes_per_estimate: bytes that must leave the boards per estimate, as implemented
    :type bytes_per_estimate: float
    :param t_comp_s: host computation per estimate measured on this machine, s
    :type t_comp_s: float
    :param min_bytes_board_side: bytes per estimate for a board-side implementation
    :type min_bytes_board_side: float
    :param prf_hz: iteration rate the method ran at (caps the rate), Hz
    :type prf_hz: float or None
    :param link_bytes_s: link throughput, B/s
    :type link_bytes_s: float
    :param overhead_s: fixed per-result turnaround added to the latency (live realtime path:
        config.RESULT_LATENCY_S, ~2 ms, Linux host, unmeasured here); pipelined, so not a rate cap
    :type overhead_s: float
    :returns: n_events, gather_s, bytes, transfer_s, t_comp_s, latency_s (gather + transfer +
        compute + overhead), max_rate_hz (readout-, compute- and acquisition-limited), and the board-side figures
    :rtype: dict
    """
    tr = bytes_per_estimate / link_bytes_s
    caps = {"link": link_bytes_s / max(bytes_per_estimate, 1e-9), "compute": 1.0 / max(t_comp_s, 1e-9),
            "acquisition": 1.0 / max(L_acq_s, 1e-9)}
    tr_min = min_bytes_board_side / link_bytes_s
    return {"method": method, "n_events": int(n_events), "gather_s": float(L_acq_s),
            "bytes_per_estimate": float(bytes_per_estimate), "transfer_s": tr, "t_comp_s": float(t_comp_s),
            "overhead_s": float(overhead_s), "latency_s": L_acq_s + tr + t_comp_s + overhead_s, "max_rate_hz": float(min(caps.values())),
            "limited_by": min(caps, key=caps.get), "ran_at_hz": prf_hz,
            "board_side_min_bytes": float(min_bytes_board_side),
            "board_side_max_rate_hz": float(min(link_bytes_s / max(min_bytes_board_side, 1e-9), 1.0 / max(L_acq_s, 1e-9))),
            "link_bytes_s": link_bytes_s}


def look_readout_bytes(looks: list, channels, fs: float, gate_s: float = GATE_S,
                       search_s: float = 1.5 * T0_S) -> tuple[int, int]:
    """Minimal readout of a set of looks: (a) raw RF of only the looks' receive channels over the
    gate + search margin (host correlator, restricted receive), (b) per-board partial beam sums
    over the same span (board-side beamforming, host correlator).

    :param looks: looks
    :type looks: list of Look
    :param channels: stored channels (board of each element)
    :type channels: array_io.ChannelMap
    :param fs: sampling rate, Hz
    :type fs: float
    :param gate_s: gate, s
    :type gate_s: float
    :param search_s: lag search half-width beyond the gate, s
    :type search_s: float
    :returns: (bytes_restricted_rf, bytes_board_beams)
    :rtype: tuple of int
    """
    n_s = int(np.ceil((gate_s + 2 * search_s) * fs))
    board = dict(zip(map(int, channels.element), map(int, channels.board)))
    pairs = {(e, el) for lk in looks for e in lk.evs for el in lk.rx}
    beams = {(lk.evs, b) for lk in looks for b in {board.get(el, -1) for el in lk.rx}}
    return 2 * n_s * len(pairs), 4 * n_s * len(beams)
