"""Bench driver for the dylan_* functions of TREATMENTScript_20261117.

Repeats that script's ``__main__`` setup, then calls the functions named on
RUN_FUNCS one at a time. Lives beside the treatment script because the SDK
writes ``outdata*.npz`` next to ``sys.argv[0]`` (sukesChip plotting/base.py:81)
and the treatment functions glob for them in their own directory.

With USE_POWER_SUPPLY False the high-voltage supply is never contacted: the
boards run the full command tree, including the output trigger, but nothing is
transmitted and receive data is ADC noise.
"""

import faulthandler
import multiprocessing
import os
import shutil
import signal
import time

import numpy as np

from histotripsy.server import arrayServer

import TREATMENTScript_20261117 as ts

USE_POWER_SUPPLY  = False                   # True contacts and enables the HV supply
PS_VOLTAGE        = 40                      # V, matches VOLTAGE in the cluster functions
PS_CURRENT        = 5                       # A, matches the dylan_* functions

BOARDS            = np.arange(34)           # liver array: 33 receive boards + trigger board 33
RUN_FUNCS         = ("dylan_pingClusters",) # methods of TREATMENTFuncs, run in this order

TREATMENT_DIR     = os.path.join(ts.SCRIPT_DIR, "bench_test") + os.sep
RUN_TAG           = time.strftime("gate_%H%M%S")  # prefix of this run's diagnostic files

GATE_T_ACQ        = None                    # us after fire; None keeps the script's RESP_GATING_T_ACQ
GATE_DURATION     = None                    # s; None keeps the script's RESP_GATING_DURATION
GATE_LOG_MAX      = 45.0                    # s of continuous hold after which the run stops itself
GATE_LOG_EVERY    = 200                     # gate checks between writes of the log to disk


class BenchDATAProcFuncs(ts.DATAProcFuncs):
    """DATAProcFuncs that records what the respiratory gate sees.

    Keeps a copy of the reference acquisition (the treatment script removes its
    own after use), the thresholds identifyRefWf derives from it, and every
    value the boards return to detectRespMotionFast. A gate that never opens
    would otherwise fire interrogation pulses until killed, so the run sends
    itself SIGINT after GATE_LOG_MAX seconds of one continuous hold; the Transducer's Ctrl+C
    path then turns the supply output off.
    """

    def identifyRefWf(self) -> None:
        """Copy the reference file aside, then identify and record thresholds.

        :returns: None
        """
        shutil.copy(self.cSavedFileName, f"{TREATMENT_DIR}{RUN_TAG}_ref_wfs.npz")
        super().identifyRefWf()
        np.savez(f"{TREATMENT_DIR}{RUN_TAG}_thresholds.npz",
                 threshVals=self.threshVals, refRespWf=self.refRespWf,
                 rcvIdx=np.asarray(self.dataProc.rcvIdx))
        self._gate_log = []  # rows of (unix time s, summed board value, motion flag)
        self._hold_start = None  # unix time s the current continuous hold began
        self._last_check = 0.0

    def detectRespMotionFast(self) -> float:
        """Run the gate decision and log it.

        :returns: sum over boards of the on-board difference-from-reference energy
        :rtype: float, ADC counts squared
        """
        val = super().detectRespMotionFast()
        self._gate_log.append((time.time(), float(val), float(self.respMotionDetected)))
        now = self._gate_log[-1][0]
        if not self.respMotionDetected or self._hold_start is None or now - self._last_check > 1.0:
            self._hold_start = now  # gate opened, or a new gate entry began
        self._last_check = now
        if len(self._gate_log) % GATE_LOG_EVERY == 0:
            np.save(f"{TREATMENT_DIR}{RUN_TAG}_gate_log.npy", np.array(self._gate_log))
        if now - self._hold_start > GATE_LOG_MAX:
            np.save(f"{TREATMENT_DIR}{RUN_TAG}_gate_log.npy", np.array(self._gate_log))
            os.kill(os.getpid(), signal.SIGINT)
        return val


def main() -> None:
    """Connect, configure as the treatment script does, and run RUN_FUNCS.

    :returns: None
    """
    os.makedirs(TREATMENT_DIR, exist_ok=True)
    # `kill -USR1 <pid>` dumps every thread's Python stack to stderr without stopping the run
    faulthandler.register(signal.SIGUSR1, all_threads=True)

    sync_broke_flag = multiprocessing.Value("i", 0)
    cav_detected_count = multiprocessing.Value("i", 0)
    t = arrayServer.Transducer(BenchDATAProcFuncs(
        doPlot=1, treatmentDir=TREATMENT_DIR,
        syncBrokeFlag=sync_broke_flag, cavDetectedCount=cav_detected_count))
    t.connectToFpgas(boards=BOARDS)
    t.clearStartupErrorMsgs()
    t.hostDataProcFuncs = t.userClass.hostDataProcFuncs

    if USE_POWER_SUPPLY:
        t.connectToPowerSupply()
        t.setPowerSupplyVoltage(PS_VOLTAGE)
        t.setPowerSupplyCurrent(PS_CURRENT)
        t.enablePowerSupplyOutput()

    t.setActiveTransducers(np.arange(0, t.nEls, 1).astype(int))
    t.setVarAttenRestLvl(1)
    t.setAdcReferenceVals(gain=0)

    treat_funcs = ts.TREATMENTFuncs(t, TREATMENT_DIR, cav_pressure=0,
                                    resp_gating_t_acq=ts.RESP_GATING_T_ACQ,
                                    resp_gating_duration=ts.RESP_GATING_DURATION)
    treat_funcs.syncBrokeFlag = sync_broke_flag
    treat_funcs.cavDetectedCount = cav_detected_count
    treat_funcs.ps_voltage = PS_VOLTAGE
    if GATE_T_ACQ is not None:
        treat_funcs.tAcq_resp_gating = GATE_T_ACQ
    if GATE_DURATION is not None:
        treat_funcs.resp_gating_signal_duration = GATE_DURATION

    for name in RUN_FUNCS:
        print(f"\n=== BENCH {name}: start ===")
        getattr(treat_funcs, name)()
        print(f"\n=== BENCH {name}: returned ===")
        gate_log = getattr(t.userClass, "_gate_log", [])
        if gate_log:
            np.save(f"{TREATMENT_DIR}{RUN_TAG}_gate_log.npy", np.array(gate_log))


if __name__ == "__main__":
    main()
