"""Operator checks shared by session_calibration.py and hw_checkout.py.

- ``guided_axis_check``: small slow moves along the taught A z and A x; the operator types which
  way the phantom moved. A reversed axial jog (which would send every "+z" excursion toward the
  elements) or a wrong lateral sign aborts. The fence cannot see these errors: it uses the same
  calibration.
- ``focal_motion``: from a full-aperture focused acquisition during a small pivot, how far the
  focal region moved (axial from the phase of the receive-focused focal signal, plus its
  decorrelation). A wrong tool offset moves the "fixed" phantom point by ~2 L sin(theta/2).
  UNTESTED on hardware; smoke-tested on the synthetic source only.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np

from . import arm_io, config as C
from .geometry import Frames, RuntimeFence, hold, move_linear, validate_trajectory

AXIS_CHECK_M      = 0.003        # m, size of each guided move
AXIS_CHECK_SPEED  = 0.002        # m/s
AXIS_CHECK_ACCEL  = 0.02         # m/s^2
AXIS_CHECK_HOLD_S = 1.5          # s, hold at the far point so the operator can look
AXIS_EXPECT       = {"z": ("away", ("away", "toward")), "x": ("same", ("same", "opposite"))}
PIVOT_AXIAL_TOL_M = 0.3e-3       # m, focal-region axial shift above this flags the offset
PIVOT_CORR_MIN    = 0.8          # focal-signal correlation below this flags the offset


class CheckFailed(RuntimeError):
    """An operator check disagreed with the calibration; nothing is saved or run."""


def axis_move(axis: str, d_m: float = AXIS_CHECK_M) -> object:
    """Home -> d along A ``axis`` -> hold -> home, slow and smooth.

    :param axis: "x", "y" or "z"
    :type axis: str
    :param d_m: distance, m
    :type d_m: float
    :returns: trajectory
    :rtype: geometry.Trajectory
    """
    u = np.eye(3)["xyz".index(axis)]
    z, I = np.zeros(3), np.eye(3)
    tr = hold(z, I, 0.3).then(move_linear(z, I, d_m * u, AXIS_CHECK_SPEED, AXIS_CHECK_ACCEL))
    tr = tr.then(hold(d_m * u, I, AXIS_CHECK_HOLD_S)).then(move_linear(d_m * u, I, z, AXIS_CHECK_SPEED, AXIS_CHECK_ACCEL))
    tr = tr.then(hold(z, I, 0.3))
    tr.meta = {"kind": "axis_check", "axis": axis, "d_m": d_m}
    return tr


def stream(arm, frames: Frames, env, tr, plog: arm_io.PoseLogger, setpoints: arm_io.SetpointBox) -> arm_io.StreamResult:
    """Validate against the measured pose and stream on the calling thread (no array involved).

    :returns: stream result
    :rtype: arm_io.StreamResult
    """
    limits = arm_io.default_limits()
    cur = np.asarray(plog.latest()[3:9], float)
    validate_trajectory(tr, frames, env, limits, current_tcp=cur)
    return arm_io.stream_trajectory(arm, frames.tcp_from_array(tr.p, tr.R), fence=RuntimeFence(frames, env),
                                    plog=plog, setpoints=setpoints, stop_event=threading.Event(), limits=limits)


def guided_axis_check(arm, frames: Frames, env, plog: arm_io.PoseLogger, setpoints: arm_io.SetpointBox,
                      ask: Callable[[str], str], require: Callable) -> dict:
    """Move +AXIS_CHECK_M along A z, then A x; the operator types what was seen.

    z: "away" (from the array) or "toward"; x: "same" or "opposite" (as the lateral teaching jog).
    Every move needs the typed GO_WORD (``require``); a wrong or unknown answer raises CheckFailed.

    :param require: session.require_word-like (ask, prompt) -> None, raises on no
    :type require: callable
    :returns: {"z": answer, "x": answer, "ok": True}
    :rtype: dict
    :raises CheckFailed: mismatch
    """
    out = {}
    for axis in ("z", "x"):
        exp, choices = AXIS_EXPECT[axis]
        what = "+A z (should move AWAY from the array face)" if axis == "z" else \
            "+A x (should move the SAME way as your lateral teaching jog)"
        require(ask, f"Guided move {AXIS_CHECK_M * 1e3:.0f} mm along {what} at {AXIS_CHECK_SPEED * 1e3:.0f} mm/s "
                     "and back. Watch the phantom.")
        res = stream(arm, frames, env, axis_move(axis), plog, setpoints)
        if res.reason != "done":
            raise CheckFailed(f"axis {axis}: move did not finish ({res.reason})")
        try:
            ans = ask(f"Which way did the phantom move? type {' / '.join(choices)}: ").strip().lower()
        except EOFError:
            ans = ""
        out[axis] = ans
        if ans != exp:
            raise CheckFailed(f"axis {axis}: operator saw {ans!r}, calibration expects {exp!r}; re-teach the axes")
    out["ok"] = True
    return out


def focal_signal(wfs: np.ndarray, rx_offset_s: np.ndarray, fs_hz: float, t0_s: float, gate_s: float = 1.5e-6,
                 r_m: float = C.ARRAY_RADIUS_M, c_m_s: float = C.SOUND_SPEED_M_S) -> np.ndarray:
    """Receive-focused analytic focal signal per pulse: records shifted by their receive offsets,
    summed over channels (every element is R from the focus), gated +/- gate_s about 2R/c.

    :param wfs: records, (n, n_ch, n_samples) int16; sample 0 at ``t0_s`` after the fire
    :type wfs: ndarray
    :param rx_offset_s: per-channel record offset (ChannelMap.rx_offset_s), (n_ch,) s
    :type rx_offset_s: ndarray
    :returns: complex gated signal, (n, n_gate)
    :rtype: ndarray
    """
    from scipy.signal import hilbert
    w = np.asarray(wfs, np.float64)
    ns = w.shape[-1]
    f = np.fft.rfftfreq(ns, 1.0 / fs_hz)
    W = np.fft.rfft(w, axis=-1) * np.exp(2j * np.pi * f[None, None, :] * np.asarray(rx_offset_s)[None, :, None])
    beam = np.fft.irfft(W, ns, axis=-1).sum(axis=1)                 # record offset undone, then summed
    t = t0_s + np.arange(ns) / fs_hz
    g = np.abs(t - 2 * r_m / c_m_s) <= gate_s
    return hilbert(beam, axis=-1)[:, g]


def focal_motion(sig: np.ndarray, home: np.ndarray, f0_hz: float = C.F0_HZ, c_m_s: float = C.SOUND_SPEED_M_S) -> dict:
    """Axial shift (phase of the focal signal vs the mean home pulse) and correlation per pulse.

    :param sig: focal_signal output, (n, n_gate)
    :type sig: ndarray
    :param home: indices of pulses at home (reference)
    :type home: ndarray
    :returns: axial_m (n,), corr (n,), max_axial_m, min_corr, flag (offset suspect)
    :rtype: dict
    """
    ref = sig[np.asarray(home, int)].mean(axis=0)
    inner = sig @ np.conj(ref)
    corr = np.abs(inner) / (np.linalg.norm(sig, axis=1) * np.linalg.norm(ref) + 1e-30)
    axial = np.unwrap(np.angle(inner)) * c_m_s / (4 * np.pi * f0_hz)
    axial -= np.median(axial[np.asarray(home, int)])
    mx, mn = float(np.max(np.abs(axial))), float(np.min(corr))
    return {"axial_m": axial, "corr": corr, "max_axial_m": mx, "min_corr": mn,
            "flag": bool(mx > PIVOT_AXIAL_TOL_M or mn < PIVOT_CORR_MIN)}
