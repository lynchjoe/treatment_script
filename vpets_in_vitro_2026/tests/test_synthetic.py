import time

import numpy as np
import pytest

from common import array_io as A, config as C, geometry as G
from common.synthetic import SyntheticModel


def _corr(a, b):
    a, b = a.astype(float).ravel(), b.astype(float).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def _render(m, ev, p, R=None):
    p = np.atleast_2d(p)
    R = np.repeat(np.eye(3)[None], len(p), 0) if R is None else R
    return m.render(ev, p, R, noise=False, as_float=True)


def test_scale_and_dtype(model_small):
    ev = A.interrogation_event()
    w = model_small.render(ev, np.zeros((2, 3)), np.repeat(np.eye(3)[None], 2, 0), rng=np.random.default_rng(1))
    assert w.dtype == np.int16 and w.shape == (2, 16, 400)
    rms = np.sqrt(np.mean(w.astype(float) ** 2))
    assert 0.5 * C.SYN_ECHO_RMS_COUNTS < rms < 2 * C.SYN_ECHO_RMS_COUNTS
    assert not np.array_equal(w[0], w[1])  # independent noise


def test_smooth_with_small_motion(model_small):
    ev = A.interrogation_event()
    d = np.array([0, 2.5e-6, 25e-6, 100e-6, 500e-6, 2e-3])
    w = _render(model_small, ev, np.column_stack([np.zeros(len(d)), np.zeros(len(d)), d]))
    c = [_corr(w[0], w[i]) for i in range(len(d))]
    # 25 um axial = 0.16 rad of round-trip phase at 750 kHz: cos(0.16) = 0.988
    assert c[1] > 0.9999 and c[2] > 0.98
    assert all(np.diff(c[:5]) < 0)          # decorrelates monotonically at first
    assert c[5] < 0.8                        # a 2 mm move changes the record substantially


def test_rotation_about_phantom_point(channels_small, element_table):
    ev = A.interrogation_event()
    q = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0]])
    R = G.axis_angle_R([0, 1, 0], np.deg2rad(3.0))[None]
    out = {}
    for name, qi in (("near", q[:1]), ("far", q[1:])):
        m = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"],
                           ~element_table["bad_tx"], scatterers=(qi, np.ones(1)))
        a, b = _render(m, ev, np.zeros(3)), m.render(ev, np.zeros((1, 3)), R, noise=False, as_float=True)
        out[name] = _corr(a, b)
    assert out["near"] > 0.9999
    assert out["far"] < 0.9
    # the scatterer positions themselves
    m = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"],
                       n_scatterers=2000)
    disp = np.linalg.norm(m.positions(np.zeros(3), R[0]) - m.q, axis=1)
    r = np.linalg.norm(m.q, axis=1)
    assert np.allclose(disp, 2 * r * np.sin(np.deg2rad(3) / 2) * np.linalg.norm(np.cross(m.q / r[:, None], [0, 1, 0]),
                                                                                    axis=1), atol=1e-12)


def test_window_selects_depth(channels_small, element_table):
    ev = A.interrogation_event()
    peaks = {}
    for z in (-0.02, 0.0, 0.002, 0.02, 0.06):
        m = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"],
                           ~element_table["bad_tx"], scatterers=(np.array([[0, 0, z]]), np.ones(1)),
                           active_radius_m=0.2, apply_sync_lag=False)
        w = _render(m, ev, np.zeros(3))[0]
        peaks[z] = (np.abs(w).max(), int(np.argmax(np.abs(w).max(axis=0))))
    assert peaks[-0.02][1] < peaks[0.0][1] < peaks[0.002][1]
    # the window ends ~8 us (~6 mm) past the focal echo: 2 cm and 6 cm beyond the focus fall outside it
    assert peaks[0.02][0] < 1e-6 * peaks[0.0][0] and peaks[0.06][0] < 1e-6 * peaks[0.0][0]
    # focal echo ~ 2 R / c after the fire, within the window
    t_peak = C.RX_START_S + peaks[0.0][1] / C.RX_FS_HZ
    assert t_peak == pytest.approx(2 * C.ARRAY_RADIUS_M / C.SOUND_SPEED_M_S, abs=6e-6)


def test_sync_lag_shifts_records(channels_small, element_table):
    ev = A.interrogation_event()
    sc = (np.array([[0, 0, 0.0]]), np.ones(1))
    m0 = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"],
                        scatterers=sc, apply_sync_lag=False)
    m1 = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"],
                        scatterers=sc, apply_sync_lag=True)
    a, b = _render(m0, ev, np.zeros(3))[0], _render(m1, ev, np.zeros(3))[0]
    k = int(np.argmax(channels_small.sync_lag))
    shift = C.SYNC_LAG_S_PER_TICK * channels_small.sync_lag[k] * C.RX_FS_HZ
    lag = np.argmax(np.correlate(b[k], a[k], "full")) - (len(a[k]) - 1)
    assert lag == pytest.approx(shift, abs=1.0)


def test_arbitrary_event(model_small):
    sub = A.EventSpec("sub", (A.TxGroup(tuple(range(0, 40)), 2e-6, 0.3e-6, None, tuple(np.linspace(0, 3e-6, 40))),
                              A.TxGroup(tuple(range(100, 120)), 0.0, 0.2e-6, (0.0, 0.005, 0.0))),
                      rx_start_s=160e-6, rx_duration_s=60e-6, fs_hz=50e6 / 8)
    sub.validate()
    w = model_small.render(sub, np.zeros((1, 3)), np.eye(3)[None])
    assert w.shape == (1, 16, sub.n_samples) and np.abs(w).max() > 5 * C.SYN_NOISE_COUNTS


@pytest.mark.clock_speedup(1)
def test_render_speed_full_channels(element_table):
    """2000 pulses x 238 channels x 400 samples should render in about two minutes."""
    ch = A.load_channel_map()
    ev = A.interrogation_event()
    m = SyntheticModel(ch.xyz_m, ch.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"], scale_event=ev)
    n = 10
    t = time.perf_counter()
    m.render(ev, np.zeros((n, 3)), np.repeat(np.eye(3)[None], n, 0))
    per = (time.perf_counter() - t) / n
    print(f"render: {per * 1e3:.1f} ms/pulse -> {per * 2000:.0f} s for 2000 pulses")
    assert per * 2000 < 180


def test_default_phantom_focal_speckle(element_table):
    """DEFAULT phantom: a small pivot about the phantom point barely changes the receive-focused
    focal signal of a full-aperture focused event, while the pre/post-focal records change a lot;
    a pure translation changes every part comparably."""
    ch = A.load_channel_map()
    ok = ~element_table["bad_tx"]
    ok[list(C.TX_DEAD_ELEMENTS)] = False
    m = SyntheticModel(ch.xyz_m, ch.sync_lag, element_table["xyz_m"], ok, apply_sync_lag=False,
                       scale_event=A.interrogation_event())
    full = A.EventSpec("full", (A.TxGroup(tuple(int(i) for i in np.flatnonzero(ok)), 0.0, 0.12e-6),),
                       rx_start_s=150e-6, rx_duration_s=80e-6)
    states = [(np.zeros(3), np.eye(3)), (np.zeros(3), G.axis_angle_R([1, 0, 0], np.deg2rad(0.5))),
              (np.array([0, 0, 0.1e-3]), np.eye(3))]
    w = m.render(full, np.array([s[0] for s in states]), np.array([s[1] for s in states]), noise=False, as_float=True)
    t = full.rx_start_s + np.arange(full.n_samples) / full.fs_hz
    tf = 2 * C.ARRAY_RADIUS_M / C.SOUND_SPEED_M_S
    gate = lambda a, b: (t >= tf + a) & (t < tf + b)
    parts = {"focal_beam": lambda x: x.sum(axis=0)[gate(-1.5e-6, 1.5e-6)],   # every element is R from the focus
             "pre": lambda x: x[:, gate(-25e-6, -5e-6)], "post": lambda x: x[:, gate(5e-6, 25e-6)]}
    ch_ = {k: [float(np.linalg.norm(f(w[j]) - f(w[0])) / np.linalg.norm(f(w[0]))) for j in (1, 2)]
           for k, f in parts.items()}
    print("\nrelative change [pivot 0.5 deg, translate 0.1 mm]:", {k: np.round(v, 4).tolist() for k, v in ch_.items()})
    assert ch_["focal_beam"][0] < 0.15 * min(ch_["pre"][0], ch_["post"][0])
    tr = [ch_[k][1] for k in parts]
    assert min(tr) > 0.2 and max(tr) / min(tr) < 1.6
