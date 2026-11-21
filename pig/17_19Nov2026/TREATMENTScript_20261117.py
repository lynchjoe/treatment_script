"""Pig treatment, 17-19 Nov 2026: run parameters and the list of steps to run.

This is the file to edit and run. Set the parameters below, uncomment the step to
run under ``__main__``, and run the file. Everything it calls lives beside it:

  treatment_funcs.py     TREATMENTFuncs: gating, threshold test, dose check, treatment
  treatment_workflow.py  host-side steps between array commands (pressures, dose plan)
  resp_gating_host.py    DATAProcFuncs: host callbacks that decide the gate
  dylan_funcs.py         dylan_* methods
  ellen_funcs.py         ellen_* methods and their viewers

Running this file connects to the array, enables the high-voltage supply at
PS_VOLTAGE, and fires whatever is uncommented. The dylan_* and ellen_* functions set
the supply voltage again themselves, from constants inside each function.
"""

import multiprocessing
import os

import numpy as np

from histotripsy.server import arrayServer

import treatment_workflow as workflow
from ellen_funcs import view_gain_data, view_ace_data, view_pulse_echo, view_correction
from resp_gating_host import DATAProcFuncs
from treatment_funcs import TREATMENTFuncs

SCRIPT_DIR = os.path.dirname(__file__)

LOC_NUM               = 1                 # treatment location; selects the registration-lesion layout
STEERING_WIDTH        = 11                # mm, width of the treated volume
TREATMENT_DIR         = f"./pig/17_19Nov2026/save_data/loc{LOC_NUM}/"  # relative to the directory the script is run from

CAV_PRESSURE          = 50                # MPa, starting estimate of the cavitation pressure
PS_VOLTAGE            = 70                # V, supply voltage at connect and for pressure queries
PS_CURRENT            = 9                 # A, supply current limit

# Respiratory-gating receive window. The water-tank plate echo sits near 200 us;
# the 28 May 2026 pig treatment used 50 us (tissue backscatter).
RESP_GATING_T_ACQ     = 150               # us, receive start after the interrogation fire
RESP_GATING_DURATION  = 100e-6            # s, receive length

BOARDS                = np.arange(34)     # liver array: receive boards 0-32 and trigger board 33
VAR_ATTEN_REST_LVL    = 0                 # variable attenuator on
ADC_GAIN              = 0                 # dB, default receive gain
DO_PLOT               = 1                 # 1 plots every realtime pulse


def setup() -> tuple:
  """Connect to the array and the supply, and build the treatment object.

  Enables the supply output at PS_VOLTAGE and PS_CURRENT: after this returns, any
  executed command that fires will transmit.

  :returns: (t, treatFuncs), the connected Transducer and the TREATMENTFuncs built on it
  :rtype: tuple
  """
  if not(os.path.isdir(TREATMENT_DIR)):
    os.makedirs(TREATMENT_DIR)

  syncBrokeFlag = multiprocessing.Value("i",0)
  cavDetectedCount = multiprocessing.Value("i",0)
  t = arrayServer.Transducer(DATAProcFuncs(doPlot=DO_PLOT,treatmentDir=TREATMENT_DIR,syncBrokeFlag=syncBrokeFlag,cavDetectedCount=cavDetectedCount))

  t.connectToFpgas(boards=BOARDS)
  t.hostDataProcFuncs = t.userClass.hostDataProcFuncs

  t.connectToPowerSupply()
  t.setPowerSupplyVoltage(PS_VOLTAGE)
  t.setPowerSupplyCurrent(PS_CURRENT)
  t.enablePowerSupplyOutput()

  t.setActiveTransducers(np.arange(0,t.nEls,1).astype(int))
  t.setVarAttenRestLvl(VAR_ATTEN_REST_LVL)
  t.setAdcReferenceVals(gain=ADC_GAIN)

  treatFuncs = TREATMENTFuncs(t,TREATMENT_DIR,CAV_PRESSURE,
                              resp_gating_t_acq=RESP_GATING_T_ACQ,
                              resp_gating_duration=RESP_GATING_DURATION)
  treatFuncs.syncBrokeFlag = syncBrokeFlag
  treatFuncs.cavDetectedCount = cavDetectedCount
  treatFuncs.ps_voltage = PS_VOLTAGE
  return t, treatFuncs


if __name__ == "__main__":

  t, treatFuncs = setup()

  # === Ellen: these can happen whenever ===

  # gaindata = treatFuncs.ellen_setGain()
  # view_gain_data(gaindata)
  ace = treatFuncs.ellen_rcvCol()
  view_ace_data(ace)
  # corr = treatFuncs.ellen_doSVDACEAC()   # writes current_correction.npy from the last ellen_rcvCol
  # view_correction(*corr)
  # treatFuncs.ellen_measThresh()   2      # needs the current_correction.npy written above
    # treatFuncs.ellen_measThresh_noAC()    # same sweep, no aberration correction, no file needed
  # treatFuncs.ellen_resp_cycle()
  # wfs = treatFuncs.ellen_pulse_echo()
  # view_pulse_echo(wfs)

  # === Dylan ===

  # treatFuncs.dylan_pingClusters()
  # treatFuncs.dylan_pingClusters_scany()
  # treatFuncs.dylan_cavi()
  # treatFuncs.dylan_pingClusterRec()

  # === Treatment: run in this order, in one session ===

  # 1. find the cavitation pressure at the test location
  # workflow.find_cavitation_threshold(treatFuncs, TREATMENT_DIR)

  # 2. prompt for the pressure to use and set the treatment pressures
  # workflow.set_treatment_pressure(t, treatFuncs, PS_VOLTAGE)

  # 3. dose-check data at 27 locations
  # treatFuncs.getPreTreatment27PtDoseCheckData_RespGated_PerPtTransfer(is_ref_wf=False)
  #   optional, left commented out in the 28 May 2026 script:
  #   treatFuncs.doAutoGain()
  #   treatFuncs.getPreTreatment27PtDoseCheckData_RespGated_PerPtTransfer(is_ref_wf=True)

  # 4. prescribe the dose: steering locations and sweep counts
  # workflow.prescribe_dose(t, treatFuncs, TREATMENT_DIR, LOC_NUM, STEERING_WIDTH)

  # 5. go
  # treatFuncs.acquireCavDetectRef_All()
  # treatFuncs.doRespGatedTreatment_All()
