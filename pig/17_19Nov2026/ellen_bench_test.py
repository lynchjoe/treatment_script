"""Water-tank bench driver for the ellen_* functions of TREATMENTScript_20261117.

Runs the function named by the FUNC environment variable (argv would be parsed as a
board list) with the bench envelope below instead of the pig values. ellen_funcs.py
is not edited: its source is loaded, the constants on SUBSTITUTIONS are replaced,
and the result is installed as the ``ellen_funcs`` module before anything imports
it, so the code under test is otherwise the file as written. Saves go under
BENCH_ELLEN_DIR, away from the experiment's own save_data/ellen/.

Lives beside the treatment script because the SDK writes ``outdata*.npz`` next to
``sys.argv[0]`` and the ellen functions glob for them in their own directory.

With USE_POWER_SUPPLY False the supply is never contacted. Before the supply is
enabled the boards' pressure model is queried for every fire the run makes, and the
run stops if any exceeds P_MAX.
"""

import faulthandler
import multiprocessing
import os
import re
import signal
import sys
import time
import types

import numpy as np

SCRIPT_DIR        = os.path.dirname(os.path.abspath(__file__))

USE_POWER_SUPPLY  = False                   # True contacts and enables the HV supply
PS_VOLTAGE        = 40                      # V, bench ceiling
PS_CURRENT        = 5                       # A, bench current limit
CT_BENCH          = 0.12                    # us, bench charge time (the array's minimum)
CT_BENCH_HIGH     = 0.15                    # us, the high charge time of the alternating pairs
P_MAX             = 10.0                    # MPa, no fire in the run may be modelled above this

BOARDS            = np.arange(34)           # liver array: 33 receive boards + trigger board 33
FUNC              = os.environ.get("FUNC", "")

BENCH_ELLEN_DIR   = "/Users/joel/research/treatment_script/pig/17_19Nov2026/save_data/bench_test/ellen/"
RUN_TAG           = time.strftime("gate_%H%M%S")  # prefix of this run's gate log
GATE_HOLD_MAX     = 45.0                    # s of continuous hold after which the run stops itself
# 1 reports "no motion" on every check. For a tank with nothing moving: the thresholds
# then come from noise and land below the noise floor, so the real gate never opens.
GATE_FORCE_OPEN   = bool(int(os.environ.get("GATE_FORCE_OPEN", "0")))

# (text in ellen_funcs.py, replacement, expected count)
SUBSTITUTIONS = (
    ('ELLEN_DIR = "/Users/joel/research/treatment_script/pig/17_19Nov2026/save_data/ellen/"',
     f'ELLEN_DIR = "{BENCH_ELLEN_DIR}"', 1),
    ("CHARGE_TIME_HIGH = 3 # (us)", f"CHARGE_TIME_HIGH = {CT_BENCH_HIGH} # (us)", 2),
    ("CHARGE_TIME_LOW = 2 # (us)", f"CHARGE_TIME_LOW = {CT_BENCH} # (us)", 2),
    ("VOLTAGE = 80\n", f"VOLTAGE = {PS_VOLTAGE}\n", 2),
    ("CHARGE_TIME = 3 # (us)", f"CHARGE_TIME = {CT_BENCH} # (us)", 2),
    ("VOLTAGES = np.arange(10,85,10,dtype=int)", f"VOLTAGES = np.arange({PS_VOLTAGE},{PS_VOLTAGE + 5},10,dtype=int)", 2),  # one step, at the
    # voltage the gating reference was taken at: the gate does not open at any other voltage
    ("VOLTAGE = 80 # V", f"VOLTAGE = {PS_VOLTAGE} # V", 1),
    ("CHARGE_TIME = 3 # us", f"CHARGE_TIME = {CT_BENCH} # us", 1),
    ("DURATION = 20 # s", "DURATION = 2 # s", 1),
    ("CHARGE_TIME = 3e-6 # s", f"CHARGE_TIME = {CT_BENCH}e-6 # s", 1),
    # setGain on a tank signal this weak asks for more than the 31.875 dB the boards accept
    ("DO_USE_CURRENT_GAIN_VAL = 1 #", "DO_USE_CURRENT_GAIN_VAL = 0 #", 1),
)


def install_bench_ellen_funcs() -> None:
    """Install ellen_funcs with the bench constants as sys.modules['ellen_funcs'].

    Asserts each substitution's count and then that no charge time or voltage
    constant left in the source exceeds the bench envelope.

    :returns: None
    """
    path = os.path.join(SCRIPT_DIR, "ellen_funcs.py")
    src = open(path).read()
    for old, new, count in SUBSTITUTIONS:
        assert src.count(old) == count, (old, src.count(old))
        src = src.replace(old, new)
    for name, val in re.findall(r"^\s*(CHARGE_TIME\w*|VOLTAGE) = ([0-9.e-]+)", src, flags=re.M):
        v = float(val)
        if name == "VOLTAGE":
            assert v <= PS_VOLTAGE, (name, v)
        else:
            assert (v if v > 1e-3 else v * 1e6) <= CT_BENCH_HIGH + 1e-9, (name, v)  # us or s
    mod = types.ModuleType("ellen_funcs")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    sys.modules["ellen_funcs"] = mod


install_bench_ellen_funcs()

from histotripsy.server import arrayServer  # noqa: E402

import TREATMENTScript_20261117 as ts  # noqa: E402


class BenchDATAProcFuncs(ts.DATAProcFuncs):
    """DATAProcFuncs that logs the gate and stops a run whose gate never opens.

    A gate that never opens fires interrogation pulses until killed, so the run
    sends itself SIGINT after GATE_HOLD_MAX seconds of one continuous hold.
    """

    _gate_log = None

    def identifyRefWf(self) -> None:
        """Identify the reference and print the thresholds it produced.

        :returns: None
        """
        super().identifyRefWf()
        print(f"BENCH gate opens below {self.threshVals[1,0]:.4g} (threshVals {self.threshVals.round(0).tolist()})", flush=True)

    def detectRespMotionFast(self) -> float:
        """Run the gate decision and log it.

        :returns: sum over boards of the on-board difference-from-reference energy
        :rtype: float, ADC counts squared
        """
        val = super().detectRespMotionFast()
        if self._gate_log is None:
            self._gate_log = []  # rows of (unix time s, summed board value, motion flag)
            self._hold_start = None
            self._last_check = 0.0
        now = time.time()
        self._gate_log.append((now, float(val), float(self.respMotionDetected)))
        if GATE_FORCE_OPEN:
            self.respMotionDetected = 0  # logged value above is the real decision
        if not self.respMotionDetected or self._hold_start is None or now - self._last_check > 1.0:
            self._hold_start = now  # gate opened, or a new gate entry began
        self._last_check = now
        if now - self._hold_start > GATE_HOLD_MAX:
            np.save(f"{BENCH_ELLEN_DIR}{RUN_TAG}_{FUNC}_gate_log.npy", np.array(self._gate_log))
            print("\n=== BENCH gate held longer than GATE_HOLD_MAX: stopping ===", flush=True)
            os.kill(os.getpid(), signal.SIGINT)
        return val


def preflight(t: arrayServer.Transducer, treat_funcs: ts.TREATMENTFuncs) -> float:
    """Query the boards' pressure model for the fires a bench run makes.

    :param t: connected Transducer, supply not needed
    :param treat_funcs: supplies the respiratory-gating fire pattern
    :returns: largest modelled focal pressure
    :rtype: float, MPa
    """
    def fp(v, ct, loc=(0, 0, 0), elements=None):
        return float(t.queryFocalPressure(ps_voltage=v, ct=ct, loc=loc, elements=elements).focal_pressure)

    p_full = fp(PS_VOLTAGE, CT_BENCH_HIGH * 1e-6)
    p_gate = max(fp(PS_VOLTAGE, treat_funcs.ct_resp_gating,
                    (treat_funcs.bg_xLocs[m], treat_funcs.bg_yLocs[m], treat_funcs.bg_zLocs[m]),
                    treat_funcs.bg_pulse_element_list[m])
                 for m in range(len(treat_funcs.bg_pulse_fire_time)))
    p_gate_all = fp(PS_VOLTAGE, treat_funcs.ct_resp_gating)
    print(f"PREFLIGHT full array {PS_VOLTAGE} V ct {CT_BENCH_HIGH} us: {p_full:.2f} MPa", flush=True)
    print(f"PREFLIGHT gating groups {PS_VOLTAGE} V ct {treat_funcs.ct_resp_gating*1e6:.2f} us: max {p_gate:.2f} MPa "
          f"(all groups coherent at one point: {p_gate_all:.2f} MPa)", flush=True)
    return max(p_full, p_gate)


def main() -> None:
    """Connect, check the envelope, and run FUNC.

    :returns: None
    """
    os.makedirs(BENCH_ELLEN_DIR, exist_ok=True)
    faulthandler.register(signal.SIGUSR1, all_threads=True)

    sync_broke_flag = multiprocessing.Value("i", 0)
    cav_detected_count = multiprocessing.Value("i", 0)
    t = arrayServer.Transducer(BenchDATAProcFuncs(
        doPlot=1, treatmentDir=BENCH_ELLEN_DIR,
        syncBrokeFlag=sync_broke_flag, cavDetectedCount=cav_detected_count))
    t.connectToFpgas(boards=BOARDS)
    t.clearStartupErrorMsgs()
    t.hostDataProcFuncs = t.userClass.hostDataProcFuncs

    t.setActiveTransducers(np.arange(0, t.nEls, 1).astype(int))
    t.setVarAttenRestLvl(1)
    t.setAdcReferenceVals(gain=0)

    treat_funcs = ts.TREATMENTFuncs(t, BENCH_ELLEN_DIR, cav_pressure=0,
                                    resp_gating_t_acq=ts.RESP_GATING_T_ACQ,
                                    resp_gating_duration=ts.RESP_GATING_DURATION)
    treat_funcs.syncBrokeFlag = sync_broke_flag
    treat_funcs.cavDetectedCount = cav_detected_count
    treat_funcs.ps_voltage = PS_VOLTAGE

    p = preflight(t, treat_funcs)
    if p > P_MAX:
        print(f"=== BENCH preflight {p:.2f} MPa exceeds {P_MAX} MPa: not running ===", flush=True)
        return
    if FUNC == "preflight":
        print("=== BENCH preflight only: done ===", flush=True)
        return

    # the ellen functions set the supply themselves; hold them to the bench envelope
    set_v, set_i = t.setPowerSupplyVoltage, t.setPowerSupplyCurrent

    def guarded_v(voltage=0):
        assert voltage <= PS_VOLTAGE, f"voltage {voltage} V above bench ceiling"
        print(f"BENCH setPowerSupplyVoltage({voltage})", flush=True)
        if USE_POWER_SUPPLY:
            set_v(voltage)

    def guarded_i(current=0):
        assert current <= PS_CURRENT, f"current {current} A above bench limit"
        if USE_POWER_SUPPLY:
            set_i(current)

    t.setPowerSupplyVoltage, t.setPowerSupplyCurrent = guarded_v, guarded_i
    if USE_POWER_SUPPLY:
        t.connectToPowerSupply()
        set_v(PS_VOLTAGE)
        set_i(PS_CURRENT)
        t.enablePowerSupplyOutput()
    else:
        t.enablePowerSupplyOutput = lambda *a, **k: None

    print(f"\n=== BENCH {FUNC}: start ===", flush=True)
    try:
        out = getattr(treat_funcs, FUNC)()
        shapes = [np.shape(o) for o in out] if isinstance(out, tuple) else np.shape(out)
        print(f"\n=== BENCH {FUNC}: returned, shape {shapes} ===", flush=True)
    finally:
        if USE_POWER_SUPPLY:
            t.disablePowerSupplyOutput()
        gate_log = getattr(t.userClass, "_gate_log", None)
        if gate_log:
            np.save(f"{BENCH_ELLEN_DIR}{RUN_TAG}_{FUNC}_gate_log.npy", np.array(gate_log))


if __name__ == "__main__":
    main()
