"""Scatterer model that renders int16 receive records for any event definition.

Purpose: let every analysis run end to end without hardware. Not physically exact; it is
built to show the behaviours the experiments rely on: echoes change smoothly with small
rigid motion, rotation about the phantom point leaves scatterers near it almost
stationary while distant ones move, and the receive window selects depth.

Model, per pulse:

- Scatterers fixed in the phantom: home array-frame positions q (uniform in a cuboid,
  default 20 x 20 cm laterally, 10 cm along the acoustic axis, centred on the focus, ~5 per
  cm^3) plus a denser core sphere about the focus (SYN_CORE_PER_CM3 more within
  SYN_CORE_RADIUS_M) and a fully developed speckle region at the focus (SYN_FOCAL_PER_CM3
  within SYN_FOCAL_RADIUS_M: several scatterers per focal resolution cell, see config), with
  Gaussian reflectivity b; at phantom state (p, R) they sit at ``R q + p``. Optional fixed
  reflectors do not move. Only scatterers within SYN_ACTIVE_RADIUS_M of the focus are
  rendered, faded in with a cos^2 taper so crossing the edge is smooth.
- Transmit, narrowband: element i fires a Gaussian-enveloped 750 kHz pulse at
  t_i = group fire time + steering delay (to the group's focus: (max_j d_j - d_i)/c over
  the group, zero for an unsteered group) + any extra per-element delay. The incident
  field at x is collapsed to one complex amplitude U(x) = sum_i a_i exp(-j w (t_i + r_i/c - T))
  and one arrival time T(x) (amplitude-weighted mean), a_i = cos(theta_i)^n / r_i x ct_i.
  This keeps phase exact and envelope timing approximate (off-axis arrivals are not smeared).
- Receive on every stored channel: amplitude b U cos(theta_e)^n / r_e, delay T + r_e/c,
  summed at complex baseband on a fs/4 grid with a tabulated Gaussian kernel, upsampled by
  FFT and remodulated. Sample n of channel e is at rx_start + n/fs - 2 x SyncLagCorr x 10 ns
  after the event's time zero when ``apply_sync_lag`` (as on the liver array; claude-docs/
  findings/acquisition/receive-sync-lag-correction-opposite-sign.md).
- Scaled so the noise-free home interrogation record has SYN_ECHO_RMS_COUNTS RMS, plus
  Gaussian noise, rounded and clipped to the 12-bit range, int16.
"""

from __future__ import annotations

import time

import numpy as np

from . import config as C

DECIM = 4          # baseband grid = fs / DECIM
N_TAPS = 10        # baseband kernel taps
N_FRAC = 64        # tabulated sub-sample phases
PAD = 8            # coarse samples of guard on each side of the record


class SyntheticModel:
    """Render receive records of arbitrary events for given phantom states.

    :param ch_xyz: receive-channel positions in A, (n_ch, 3) m
    :type ch_xyz: ndarray
    :param ch_sync_lag: SyncLagCorr per channel, (n_ch,) ticks
    :type ch_sync_lag: ndarray
    :param tx_xyz: positions of every transmit element by global index, (n_el, 3) m
    :type tx_xyz: ndarray
    :param tx_ok: elements able to transmit (not BadTxDev), (n_el,) bool
    :type tx_ok: ndarray
    :param scatterers: (q (m, 3) m, b (m,)) or None to draw SYN_N_SCATTERERS in the cuboid
    :type scatterers: tuple or None
    :param fixed: (positions (k, 3) m, amplitudes (k,)) of reflectors that do not move, or None
    :type fixed: tuple or None
    :param seed: RNG seed for scatterers
    :type seed: int
    :param apply_sync_lag: offset each channel by its SyncLagCorr as the hardware does
    :type apply_sync_lag: bool
    :param scale_event: event used to set the amplitude scale (None: no scaling, scale = 1)
    :type scale_event: array_io.EventSpec or None
    """

    def __init__(self, ch_xyz: np.ndarray, ch_sync_lag: np.ndarray, tx_xyz: np.ndarray, tx_ok: np.ndarray,
                 scatterers: tuple | None = None, fixed: tuple | None = None, seed: int = 0,
                 apply_sync_lag: bool = True, scale_event=None, half_extent_m: np.ndarray = C.SYN_PHANTOM_HALF_M,
                 n_scatterers: int = C.SYN_N_SCATTERERS, active_radius_m: float = C.SYN_ACTIVE_RADIUS_M,
                 core_radius_m: float = C.SYN_CORE_RADIUS_M, core_per_cm3: float = C.SYN_CORE_PER_CM3,
                 focal_radius_m: float = C.SYN_FOCAL_RADIUS_M, focal_per_cm3: float = C.SYN_FOCAL_PER_CM3,
                 noise_counts: float = C.SYN_NOISE_COUNTS, sigma_s: float = C.SYN_PULSE_SIGMA_S,
                 f0_hz: float = C.F0_HZ, c_m_s: float = C.SOUND_SPEED_M_S) -> None:
        self.ch_xyz = np.asarray(ch_xyz, np.float64)
        self.ch_n = -self.ch_xyz / np.linalg.norm(self.ch_xyz, axis=1, keepdims=True)  # element normals point at the focus
        self.ch_lag_s = (C.SYNC_LAG_S_PER_TICK * np.asarray(ch_sync_lag, float)) if apply_sync_lag \
            else np.zeros(len(self.ch_xyz))
        self.tx_xyz = np.asarray(tx_xyz, np.float64)
        self.tx_ok = np.asarray(tx_ok, bool)
        rng = np.random.default_rng(seed)
        if scatterers is None:
            q = rng.uniform(-1.0, 1.0, (n_scatterers, 3)) * np.asarray(half_extent_m)
            for rad, dens in ((core_radius_m, core_per_cm3), (focal_radius_m, focal_per_cm3)):
                n_add = int(round(dens * 1e6 * 4.0 / 3.0 * np.pi * rad ** 3))
                if n_add:
                    qc = rng.uniform(-1.0, 1.0, (3 * n_add, 3)) * rad
                    q = np.concatenate([q, qc[np.linalg.norm(qc, axis=1) < rad][:n_add]])
            b = rng.normal(0.0, 1.0, len(q))
        else:
            q, b = (np.asarray(a, float) for a in scatterers)
        self.q = q.astype(np.float64)
        self.b = b.astype(np.float64)
        if fixed is None:
            self.fixed_x, self.fixed_b = np.zeros((0, 3)), np.zeros(0)
        else:
            self.fixed_x, self.fixed_b = (np.asarray(a, float) for a in fixed)
        self.active_r = active_radius_m
        self.noise = noise_counts
        self.sigma = sigma_s
        self.w0 = 2 * np.pi * f0_hz
        self.c = c_m_s
        self.scale = 1.0
        self._tx_cache: dict = {}
        if scale_event is not None:
            ref = self.render(scale_event, np.zeros((1, 3)), np.eye(3)[None], noise=False, as_float=True)
            self.scale = C.SYN_ECHO_RMS_COUNTS / max(float(np.sqrt(np.mean(ref ** 2))), 1e-30)

    # -- transmit -------------------------------------------------------------------
    def _tx_setup(self, ev) -> list:
        """Per group: element positions, fire times and amplitude weights (cached per event)."""
        key = id(ev)
        if key in self._tx_cache:
            return self._tx_cache[key][1]
        out = []
        for g in ev.tx:
            el = np.asarray(g.elements, int)
            ok = self.tx_ok[el]
            xe = self.tx_xyz[el]
            if g.focus_m is None:
                delay = np.zeros(len(el))
            else:
                d = np.linalg.norm(xe - np.asarray(g.focus_m, float), axis=1)
                delay = (d.max() - d) / self.c
            if g.delays_s is not None:
                delay = delay + np.asarray(g.delays_s, float)
            amp = np.full(int(ok.sum()), g.ct_s / C.INTERROG_CT_S)
            out.append((xe[ok], (g.at_s + delay)[ok], amp))
        self._tx_cache[key] = (ev, out)  # keep ev alive so id() stays unique
        return out

    def tx_field(self, ev, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Narrowband incident field of event ``ev`` at points ``x``.

        :param ev: event
        :type ev: array_io.EventSpec
        :param x: points in A, (m, 3) m
        :type x: ndarray
        :returns: (U (m,) complex, phase relative to T; T (m,) s arrival time)
        :rtype: tuple of ndarray
        """
        U = np.zeros(len(x), np.complex128)
        num = np.zeros(len(x))
        den = np.zeros(len(x))
        for xe, t_fire, amp in self._tx_setup(ev):
            if len(xe) == 0:
                continue
            v = x[:, None, :] - xe[None, :, :]                       # (m, ng, 3)
            r = np.sqrt(np.einsum("mgk,mgk->mg", v, v))
            nrm = -xe / np.linalg.norm(xe, axis=1, keepdims=True)
            cos = np.clip(np.einsum("mgk,gk->mg", v, nrm) / r, 0.0, None) ** C.SYN_DIRECTIVITY_EXP
            a = amp * cos / r
            tau = t_fire[None, :] + r / self.c
            U += np.sum(a * np.exp(-1j * self.w0 * tau), axis=1)
            num += np.sum(a * tau, axis=1)
            den += np.sum(a, axis=1)
        T = num / np.maximum(den, 1e-30)
        return U * np.exp(1j * self.w0 * T), T

    # -- rendering ------------------------------------------------------------------
    def positions(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """:param p: phantom-point position, (3,) m
        :type p: ndarray
        :param R: phantom rotation, (3, 3)
        :type R: ndarray
        :returns: scatterer positions in A, (m, 3) m
        :rtype: ndarray
        """
        return self.q @ np.asarray(R).T + np.asarray(p)

    def render(self, ev, p: np.ndarray, R: np.ndarray, rng: np.random.Generator | None = None,
               noise: bool = True, as_float: bool = False) -> np.ndarray:
        """Records of event ``ev`` for each phantom state.

        :param ev: event (any transmit set, steering, ct, receive window)
        :type ev: array_io.EventSpec
        :param p: phantom-point positions, (n, 3) m
        :type p: ndarray
        :param R: phantom rotations, (n, 3, 3)
        :type R: ndarray
        :param rng: noise generator (default seeded 0)
        :type rng: numpy Generator or None
        :param noise: add noise
        :type noise: bool
        :param as_float: return scaled float64 without noise rounding/clipping (diagnostics)
        :type as_float: bool
        :returns: records, (n, n_ch, n_samples) int16 counts (float64 if as_float)
        :rtype: ndarray
        """
        p = np.atleast_2d(np.asarray(p, float))
        R = np.asarray(R, float).reshape(-1, 3, 3)
        rng = rng or np.random.default_rng(0)
        fs = ev.fs_hz
        ns = ev.n_samples
        fsb = fs / DECIM
        ncoarse = int(np.ceil(ns / DECIM)) + 2 * PAD
        nch = len(self.ch_xyz)
        t0 = ev.rx_start_s - self.ch_lag_s - PAD / fsb                # time of coarse sample 0, (n_ch,)
        kern = self._kernel(fsb)
        out = np.empty((len(p), nch, ns), np.float64 if as_float else np.int16)
        for i in range(len(p)):
            x = self.positions(p[i], R[i])
            rad = np.linalg.norm(x, axis=1)
            keep = rad < self.active_r
            w = np.ones(int(keep.sum()))
            edge = rad[keep] > self.active_r - C.SYN_TAPER_M
            w[edge] = np.cos(0.5 * np.pi * (rad[keep][edge] - (self.active_r - C.SYN_TAPER_M)) / C.SYN_TAPER_M) ** 2
            xs = np.concatenate([x[keep], self.fixed_x])
            bs = np.concatenate([self.b[keep] * w, self.fixed_b])
            U, T = self.tx_field(ev, xs)
            bb = self._receive(xs, bs * U, T, t0, fsb, ncoarse, kern)        # (n_ch, ncoarse) complex
            rf = self._to_rf(bb, t0, fs, fsb, ns) * self.scale
            if as_float:
                out[i] = rf + (rng.normal(0.0, self.noise, rf.shape) if noise else 0.0)
            else:
                if noise:
                    rf = rf + rng.normal(0.0, self.noise, rf.shape)
                out[i] = np.clip(np.rint(rf), -C.ADC_FULL_SCALE - 1, C.ADC_FULL_SCALE).astype(np.int16)
        return out

    def _kernel(self, fsb: float) -> np.ndarray:
        """Gaussian envelope sampled at offsets k - frac, k = -N_TAPS/2+1 .. N_TAPS/2, (N_FRAC, N_TAPS)."""
        frac = np.arange(N_FRAC) / N_FRAC
        k = np.arange(-N_TAPS // 2 + 1, N_TAPS // 2 + 1)
        dt = (k[None, :] - frac[:, None]) / fsb
        return np.exp(-0.5 * (dt / self.sigma) ** 2)

    def _receive(self, xs: np.ndarray, amp: np.ndarray, T: np.ndarray, t0: np.ndarray, fsb: float,
                 ncoarse: int, kern: np.ndarray) -> np.ndarray:
        nch = len(self.ch_xyz)
        v = xs[:, None, :] - self.ch_xyz[None, :, :]                      # (m, n_ch, 3)
        r = np.sqrt(np.einsum("mek,mek->me", v, v))
        cos = np.clip(np.einsum("mek,ek->me", v, self.ch_n) / r, 0.0, None) ** C.SYN_DIRECTIVITY_EXP
        tau = T[:, None] + r / self.c                                    # (m, n_ch)
        a = amp[:, None] * cos / r * np.exp(-1j * self.w0 * tau)
        u = (tau - t0[None, :]) * fsb                                    # coarse position
        iu = np.floor(u).astype(np.int64)
        ok = (iu >= N_TAPS // 2) & (iu < ncoarse - N_TAPS // 2 - 1)
        mi, ei = np.nonzero(ok)
        iu, a = iu[mi, ei], a[mi, ei]
        frac = ((u[mi, ei] - iu) * N_FRAC).astype(np.int64)
        taps = kern[np.minimum(frac, N_FRAC - 1)]                        # (k, N_TAPS)
        idx = (ei * ncoarse + iu)[:, None] + np.arange(-N_TAPS // 2 + 1, N_TAPS // 2 + 1)[None, :]
        wr = (a.real[:, None] * taps).ravel()
        wi = (a.imag[:, None] * taps).ravel()
        n = nch * ncoarse
        bb = np.bincount(idx.ravel(), wr, n) + 1j * np.bincount(idx.ravel(), wi, n)
        return bb.reshape(nch, ncoarse)

    def _to_rf(self, bb: np.ndarray, t0: np.ndarray, fs: float, fsb: float, ns: int) -> np.ndarray:
        nc = bb.shape[1]
        F = np.fft.fft(bb, axis=1)
        up = np.zeros((bb.shape[0], nc * DECIM), np.complex128)
        h = nc // 2
        up[:, :h] = F[:, :h]
        up[:, -(nc - h):] = F[:, h:]
        fine = np.fft.ifft(up, axis=1) * DECIM                            # samples at t0 + m / fs
        fine = fine[:, PAD * DECIM: PAD * DECIM + ns]
        tn = (t0[:, None] + PAD / fsb) + np.arange(ns)[None, :] / fs
        return np.real(fine * np.exp(1j * self.w0 * tn))


def bench(n_pulses: int = 50, n_ch: int | None = None) -> float:
    """Time rendering of the interrogation event; returns seconds per pulse.

    :param n_pulses: pulses to render
    :type n_pulses: int
    :param n_ch: channels (None = all 238)
    :type n_ch: int or None
    :returns: s per pulse
    :rtype: float
    """
    from .array_io import interrogation_event, load_channel_map, load_element_table
    chm = load_channel_map(max_channels=n_ch)
    el = load_element_table()
    ev = interrogation_event()
    m = SyntheticModel(chm.xyz_m, chm.sync_lag, el["xyz_m"], ~el["bad_tx"], scale_event=ev)
    p = np.zeros((n_pulses, 3))
    p[:, 2] = np.linspace(0, 0.002, n_pulses)
    t = time.perf_counter()
    m.render(ev, p, np.repeat(np.eye(3)[None], n_pulses, 0))
    return (time.perf_counter() - t) / n_pulses


if __name__ == "__main__":
    s = bench()
    print(f"{s * 1e3:.1f} ms per pulse (238 ch x {round(C.RX_DURATION_S * C.RX_FS_HZ)} samples); 2000 pulses ~ {s * 2000:.0f} s")
