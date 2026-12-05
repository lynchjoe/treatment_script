"""Hardware-free fixtures. Nothing here connects to the robot, the boards or the supply.

Test clock: every test runs on a clock CLOCK_SPEEDUP times faster than the wall (``scaled_clock``),
so a simulated run keeps its 125 Hz packets, PRF pacing, holds and timeouts in simulated seconds
while taking 1/CLOCK_SPEEDUP of the wall time. It patches ``time.perf_counter``, ``time.sleep``
and ``threading.Event.wait`` for this pytest process only; no file outside tests/ changes, so a
run on hardware always uses the real clock. Not scaled: ``Condition.wait`` and ``Thread.join``
timeouts (the pose logger's poll, armctl's ``wait_fresh``, joins). Those are failure bounds only,
and they become CLOCK_SPEEDUP times more lenient in simulated time. CPU work and scheduling
jitter take CLOCK_SPEEDUP times longer in simulated time, which caps the factor: at 4 the exp4
pair's logged-path agreement (< 20 um at 25 mm/s) fails intermittently, at 5 so does a
move_pose hold (0.3 +/- 0.05 s). The exp4 pair fails ~2 runs in 5 even at 3 and never at 2, so
it carries ``@pytest.mark.clock_speedup(2)``; wall-time benchmarks carry ``clock_speedup(1)``.
``VPETS_TEST_CLOCK=1`` runs the whole suite in real time.

Parallel (pytest-xdist, ``-n 6 --dist loadgroup``): the default factor is 2, not 3. A synthetic
treatment frame is CPU-bound (~60 ms wall rendering, so ~5.5 frames per simulated second instead
of 10 even serially), and six workers slow it further. treat.py stops a run on a gap over
MAX_FRAME_GAP_S (0.5 simulated s): at 3 under ``-n 6`` the largest clean-run gap reached 0.495 s
and runs failed on it (and the gated arm missed its dose within the path); at 2 it was 0.26 s,
the margin a serial run has at 3 (0.22 s). ``VPETS_TEST_CLOCK`` overrides both defaults.

Also test-only: synthetic rendering spread over threads (``threaded_render``, bitwise identical),
script-driven dry runs on the N_SCAT_TEST phantom (``small_default_phantom``), cheaper figure
files (``low_dpi_figures``) and short operator checks (``short_operator_checks``).
"""

import json
import os
import sys
import threading
import time

import numpy as np
import pytest

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import array_io, calibration, figstyle  # noqa: E402
from common.synthetic import SyntheticModel  # noqa: E402

N_CH_TEST = 16          # reduced channel count for speed
N_SCAT_TEST = 4000      # reduced scatterer count for speed
XDIST_WORKER = "PYTEST_XDIST_WORKER" in os.environ                    # this process is a pytest-xdist worker
CLOCK_SPEEDUP = float(os.environ.get("VPETS_TEST_CLOCK", "2" if XDIST_WORKER else "3"))   # simulated s per wall s (1 = real time)
FIG_DPI_TEST = 40       # analysis figures: written and checked for existence, never looked at
RENDER_THREADS = max(1, min(6, (os.cpu_count() or 2) - 2))      # threaded_render workers
ARM_MOTION_THREADS = {"vpets-arm-stream", "vpets-arm-moves", "vpets-arm-monitor"}   # arm_io worker thread names

_PC, _SLEEP, _EVENT_WAIT = time.perf_counter, time.sleep, threading.Event.wait
_CLOCK = {"s": 1.0, "r0": 0.0, "v0": 0.0}      # simulated = v0 + (real - r0) * s


def _now() -> float:
    c = _CLOCK
    return c["v0"] + (_PC() - c["r0"]) * c["s"]


def _set_speed(s: float) -> None:
    """Change the factor without a jump in simulated time."""
    v = _now()
    _CLOCK.update(s=float(s), r0=_PC(), v0=v)


def pytest_configure(config):
    config.addinivalue_line("markers", "clock_speedup(s): run this test on a clock s times faster than the "
                                       "wall instead of CLOCK_SPEEDUP (1 = real time)")
    config.addinivalue_line("markers", "full: long simulated run; deselected unless --full is given")
    config.addinivalue_line("markers", "xdist_group(name): pytest-xdist --dist loadgroup runs the group on one worker "
                                       "(registered here too, so a run without xdist does not warn)")


FULL_FIXTURES: set[str] = set()         # fixtures whose every user is 'full' (none at present)
FULL_TESTS = {                          # simulated runs over ~15 s each whose behaviour a quick test also covers
    "test_treat.py::test_resume_from_completes_without_overdose",   # --resume-from: test_readout's resumed chain
    "test_hw_loop.py::test_treat_readback_reaches_the_summary",     # readback verdict: hw_loop prints / cold readback
}


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true", help="also run the long simulated runs (marker 'full')")


def pytest_collection_modifyitems(config, items):
    """
    Split the suite into a quick set (default) and a full set (--full).

    A test is 'full' when it is listed in FULL_TESTS or uses a fixture in FULL_FIXTURES; every
    behaviour a full test checks is also reached by a quick one (the comment on its entry).
    Naming a test or file on the command line does not bypass the split; pass --full. A stale
    name in FULL_TESTS is an error, so a renamed test cannot drop out of both sets unnoticed.

    :param config: pytest config.
    :type config: pytest.Config
    :param items: collected tests, edited in place.
    :type items: list[pytest.Item]
    :rtype: None
    """
    seen, keep, drop = set(), [], []
    for it in items:
        key = it.nodeid.split("/")[-1].split("[")[0]
        seen.add(key)
        if key in FULL_TESTS or FULL_FIXTURES & set(getattr(it, "fixturenames", ())):
            it.add_marker(pytest.mark.full)
            (keep if config.getoption("--full") else drop).append(it)
        else:
            keep.append(it)
    whole = len({it.nodeid.split("::")[0] for it in items}) > 5        # only check names on a whole-suite collection
    if whole and FULL_TESTS - seen:
        raise pytest.UsageError(f"conftest FULL_TESTS names no collected test: {sorted(FULL_TESTS - seen)}")
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(scope="session", autouse=True)
def scaled_clock():
    """Install the test clock (module docstring) for the whole session, before any fixture runs."""
    def sleep(secs: float) -> None:
        _SLEEP(max(secs, 0.0) / _CLOCK["s"])

    def event_wait(self, timeout=None):
        return _EVENT_WAIT(self, None if timeout is None else timeout / _CLOCK["s"])

    r = _PC()
    _CLOCK.update(s=CLOCK_SPEEDUP, r0=r, v0=r)
    mp = pytest.MonkeyPatch()
    mp.setattr(time, "perf_counter", _now)
    mp.setattr(time, "sleep", sleep)
    mp.setattr(threading.Event, "wait", event_wait)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _clock_speedup_marker(request):
    """``@pytest.mark.clock_speedup(s)``: that test's own factor (function-scoped fixtures and the
    test body; module-scoped fixtures it uses were built at the default)."""
    m = request.node.get_closest_marker("clock_speedup")
    if m is None:
        yield
        return
    old = _CLOCK["s"]
    _set_speed(m.args[0])
    yield
    _set_speed(old)


@pytest.fixture(scope="session", autouse=True)
def threaded_render():
    """SyntheticModel.render with its pulses spread over RENDER_THREADS threads (numpy releases the
    GIL), noise then drawn in pulse order from the caller's generator: the records are bitwise
    those of the serial render, checked here at session start. Synthetic rendering is most of
    the suite's CPU time. Serial while an arm worker thread is alive (a live segment renders
    during the motion): render threads competing for the GIL make the fake arm's streaming
    thread miss packets (exp4 pair, 6 threads: logged-path rms ~35 um instead of ~2 um; 2
    threads also failed it at times), the serial render does not."""
    from concurrent.futures import ThreadPoolExecutor
    from common import config as C
    orig = SyntheticModel.render
    pool = ThreadPoolExecutor(RENDER_THREADS, thread_name_prefix="test-render")

    def render(self, ev, p, R, rng=None, noise=True, as_float=False):
        p = np.atleast_2d(np.asarray(p, float))
        R = np.asarray(R, float).reshape(-1, 3, 3)
        if len(p) < 2 or any(t.name in ARM_MOTION_THREADS for t in threading.enumerate()):
            return orig(self, ev, p, R, rng=rng, noise=noise, as_float=as_float)
        rng = rng or np.random.default_rng(0)
        clean = list(pool.map(lambda i: orig(self, ev, p[i:i + 1], R[i:i + 1], noise=False, as_float=True)[0],
                              range(len(p))))
        out = np.empty((len(p),) + clean[0].shape, np.float64 if as_float else np.int16)
        for i, rf in enumerate(clean):                    # same draws, same order, same arithmetic as render()
            if as_float:
                out[i] = rf + (rng.normal(0.0, self.noise, rf.shape) if noise else 0.0)
            else:
                if noise:
                    rf = rf + rng.normal(0.0, self.noise, rf.shape)
                out[i] = np.clip(np.rint(rf), -C.ADC_FULL_SCALE - 1, C.ADC_FULL_SCALE).astype(np.int16)
        return out

    ch = array_io.load_channel_map(max_channels=8)
    el = array_io.load_element_table()
    ev = array_io.interrogation_event()
    m = SyntheticModel(ch.xyz_m, ch.sync_lag, el["xyz_m"], ~el["bad_tx"], n_scatterers=500, seed=3, scale_event=ev)
    p = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1e-3], [5e-4, 0.0, 0.0]])
    R = np.repeat(np.eye(3)[None], 3, 0)
    for kw in ({}, {"as_float": True}, {"noise": False, "as_float": True}):
        a = orig(m, ev, p, R, rng=np.random.default_rng(7), **kw)
        b = render(m, ev, p, R, rng=np.random.default_rng(7), **kw)
        assert a.dtype == b.dtype and np.array_equal(a, b), f"threaded render differs from SyntheticModel.render {kw}"
    mp = pytest.MonkeyPatch()
    mp.setattr(SyntheticModel, "render", render)
    yield
    mp.undo()
    pool.shutdown()


@pytest.fixture(scope="session", autouse=True)
def small_default_phantom():
    """Script-driven dry runs (no ``Devices.synthetic_model``) get the N_SCAT_TEST phantom the
    session-level tests use, instead of SyntheticSource.connect's SYN_N_SCATTERERS one: same
    construction otherwise (channels, dead transmitters, seed, scale event), about half the
    render cost. Built once per (channels, dead transmitters, seed)."""
    orig = array_io.SyntheticSource.connect
    cache: dict = {}

    def connect(self):
        if self.model is None:
            key = (tuple(self.channels.element), tuple(self.channels.tx_dead), self.seed)
            if key not in cache:
                el = array_io.load_element_table()
                ok = ~el["bad_tx"]
                ok[list(self.channels.tx_dead)] = False
                cache[key] = SyntheticModel(self.channels.xyz_m, self.channels.sync_lag, el["xyz_m"], ok,
                                            n_scatterers=N_SCAT_TEST, seed=self.seed,
                                            scale_event=array_io.interrogation_event())
            self.model = cache[key]
        return orig(self)
    mp = pytest.MonkeyPatch()
    mp.setattr(array_io.SyntheticSource, "connect", connect)
    yield
    mp.undo()


@pytest.fixture(scope="session", autouse=True)
def low_dpi_figures():
    """figstyle.apply_style at FIG_DPI_TEST dpi and without the tight bounding box (which costs a
    second draw): the same figure code runs and the same files are written, ~3x cheaper."""
    orig = figstyle.apply_style

    def apply_style():
        orig()
        import matplotlib.pyplot as plt
        plt.rcParams["savefig.dpi"] = FIG_DPI_TEST
        plt.rcParams["savefig.bbox"] = "standard"
    mp = pytest.MonkeyPatch()
    mp.setattr(figstyle, "apply_style", apply_style)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def short_operator_checks(monkeypatch):
    """Guided axis-check moves (checks.axis_move) and taught-pose averaging
    (session_calibration.mean_pose) at test length: the same streamed moves, prompts and
    averaging, ~1 s instead of ~13 s per calibration. Nothing asserts their duration."""
    from common import checks
    monkeypatch.setattr(checks, "AXIS_CHECK_SPEED", 0.01)       # m/s (envelope max 0.03)
    monkeypatch.setattr(checks, "AXIS_CHECK_ACCEL", 0.1)        # m/s^2 (envelope max 0.15)
    monkeypatch.setattr(checks, "AXIS_CHECK_HOLD_S", 0.1)       # s
    try:                                                        # session_calibration.py lives in vpets_in_vitro_2026 only
        import session_calibration
    except ImportError:
        return
    monkeypatch.setattr(session_calibration.mean_pose, "__defaults__", (0.15,))   # s, ~19 packets (>= 3 needed)


@pytest.fixture(scope="session")
def fake_cal() -> dict:
    return calibration.fake_calibration()


@pytest.fixture
def cal_path(tmp_path, fake_cal) -> str:
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(fake_cal))
    return str(p)


@pytest.fixture(scope="session")
def frames(fake_cal):
    return calibration.frames(fake_cal)


@pytest.fixture(scope="session")
def envelope(fake_cal):
    return calibration.envelope(fake_cal)


@pytest.fixture(scope="session")
def channels_small():
    return array_io.load_channel_map(max_channels=N_CH_TEST)


@pytest.fixture(scope="session")
def element_table():
    return array_io.load_element_table()


@pytest.fixture(scope="session")
def model_small(channels_small, element_table):
    return SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"],
                          ~element_table["bad_tx"], n_scatterers=N_SCAT_TEST, seed=1,
                          scale_event=array_io.interrogation_event())


@pytest.fixture
def rng():
    return np.random.default_rng(0)
