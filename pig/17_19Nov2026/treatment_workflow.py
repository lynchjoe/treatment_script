"""The host-side steps between array commands in the 17-19 Nov 2026 pig treatment.

Each function is one step of the treatment sequence in TREATMENTScript_20261117.py,
moved out of that script's ``__main__`` unchanged so that the script reads as a list
of calls. The steps share state through ``treatFuncs``: set_treatment_pressure and
prescribe_dose write the pressures, steering locations and sweep counts that
acquireCavDetectRef_All and doRespGatedTreatment_All then use, so a later step
cannot run in a session where the earlier ones were skipped.
"""

import os

import numpy as np

from histotripsy.utils.geometry.steering import HCP

import get_dose_from_spring_model as DoseModel


def find_cavitation_threshold(treatFuncs, treatmentDir: str) -> int:
  """Step pressure up at the test location until cavitation is detected, and save it.

  :param treatFuncs: connected TREATMENTFuncs
  :param treatmentDir: directory the ``cavPressure_<MPa>.npy`` file is written to
  :type treatmentDir: str, ends in a path separator
  :returns: lowest pressure at which cavitation was detected, 0 if none was
  :rtype: int, MPa
  """
  if 1:
    #fnames = glob.glob(f"{treatmentDir}cavPressure*")
    if 1:#not(len(fnames)):
      print("testPressureThresh")
      prange_base = np.arange(35,120,5)
      thresh_prange = np.arange(0.8,1.51,0.1)
      pval0 = treatFuncs.testPressureThreshold(test_pressure=prange_base,loc=treatFuncs.pressure_test_loc,do_ac=0)
      print("pressure val",pval0)
      #if not(pval0):
      #  print("NO CAVITATION DETECTED!!! EXITING."); exit(0)
      #treatFuncs.getAberrationCorrectionDelays(pval0*1.3,loc=treatFuncs.pressure_test_loc)
      #pval1 = int(np.ceil(treatFuncs.testPressureThreshold(test_pressure=thresh_prange*pval0,loc=treatFuncs.pressure_test_loc,do_ac=1)))
      pval1 = int(np.ceil(pval0))
      np.save(f"{treatmentDir}cavPressure_{pval1}.npy",pval1)
    else:
      pval1 = float(fnames[0].split("cavPressure_")[1].split(".")[0])
  return pval1


def set_treatment_pressure(t, treatFuncs, ps_voltage: float) -> None:
  """Prompt for the cavitation pressure and derive the treatment pressures from it.

  Blocks on a terminal prompt. Queries the boards' pressure model, so the array
  must be connected and no command may be running.

  :param t: connected Transducer
  :param treatFuncs: TREATMENTFuncs built on ``t``
  :param ps_voltage: supply voltage the charge times are computed for
  :type ps_voltage: float, V
  :returns: None; sets cav_pressure, treatment_pressure, treatment_pressure_headroom
    and bg_pulse_pressure on ``treatFuncs``
  """
  pstr = input("enter correct pval:")
  pval1 = int(pstr)

  

  qct = t.queryChargeTime(ps_voltage=ps_voltage,pressure=pval1)
  qfp = t.queryFocalPressure(ps_voltage=ps_voltage,ct=qct.ct*1.2)
  print(qct,qfp)
  treatment_pressure = int(np.ceil(qfp.focal_pressure))
  
  qct_tmp = t.queryChargeTime(ps_voltage=ps_voltage,pressure=treatment_pressure)
  qfp_bg = t.queryFocalPressure(ps_voltage=ps_voltage,ct=qct_tmp.ct*0.5)
  bg_pressure =  qfp_bg.focal_pressure

  treatFuncs.cav_pressure = pval1
  treatFuncs.treatment_pressure_headroom = 1.25
  treatFuncs.treatment_pressure = treatment_pressure*treatFuncs.treatment_pressure_headroom
  treatFuncs.bg_pulse_pressure = treatment_pressure/2


def prescribe_dose(t, treatFuncs, treatmentDir: str, locNum: int, steering_width: float) -> None:
  """Turn the 27-point dose-check data into steering locations and sweep counts.

  Reads the ``27pt_dose_check_data_loc*.npz`` files, estimates the pulses per
  location, generates treatment and registration-lesion locations, and writes them
  to ``treatment_steering_locations.npz``. If that file already exists it is loaded
  and the freshly generated locations are discarded, so a restarted treatment keeps
  its original plan. Ends by sizing the on-board cavitation detector.

  :param t: connected Transducer
  :param treatFuncs: TREATMENTFuncs built on ``t``
  :param treatmentDir: directory holding the dose-check files and the saved plan
  :type treatmentDir: str, ends in a path separator
  :param locNum: treatment location number; selects the registration-lesion layout
  :type locNum: int
  :param steering_width: width of the treated volume
  :type steering_width: float, mm
  :returns: None; sets the locations, dose and sweep counts on ``treatFuncs``
  """
  lifespan_data = np.zeros((3,len(treatFuncs.dose_xyz),298))
  realNucIdx = -treatFuncs.dose_monitoring_start_wrt_nuc*treatFuncs.dose_monitoring_sampling_freq
  nucIdx0 = realNucIdx - (10e-6 * treatFuncs.dose_monitoring_sampling_freq)
  nucIdx0 = 0 if (nucIdx0 < 0) else int(nucIdx0)
  nucIdx1 = nucIdx0 + int(20e-6 * treatFuncs.dose_monitoring_sampling_freq)
  colIdx0 = nucIdx1 + 1
  colIdx1 = -1
  nucIdxs, colIdxs = [nucIdx0,nucIdx1], [colIdx0,colIdx1]
  for locN in range(len(treatFuncs.dose_xyz)):
    #ref_wfdata = np.load(treatFuncs.treatmentDir+"27pt_dose_check_ref_data_loc"+str(locN)+".npz")['wfs']
    wf_data = np.load(treatFuncs.treatmentDir+"27pt_dose_check_data_loc"+str(locN)+".npz")['wfs']
    ref_wfdata = np.copy(wf_data)
    lifespan_data[0,locN,:], lifespan_data[1,locN,:], lifespan_data[2,locN,:] = DoseModel.id_collapse_simple_plus(260,treatFuncs.dose_monitoring_sampling_freq,wf_data[2:],ref_wfdata[2:],nucIdxs,colIdxs)

  np.save(treatFuncs.treatmentDir+"calculated_cavitation_lifespans.npy",lifespan_data)
  
  predicted_ppl = DoseModel.get_ppl_dose(lifespan_data[2,:,:], desired_tissue_destroyed=0.99, quantile=0.95, nPulses=298)

  num_sweeps, ppl_per_sweep, pt_spacing, treat_locs = DoseModel.get_treat_locs_and_number_of_sweeps(
        pt_spacing0 =   0.9,
        cloud_radii =         np.array([1.2,1.2,3])*0.5,
        desired_ppl =         predicted_ppl,
        steering_width =      steering_width)

  if (locNum<100) and not(os.path.exists(treatmentDir+"treatment_steering_locations.npz")):
    reg_locs = HCP().genPts(point_spacing=0.9,steering_width=4)
    match (locNum):
      case 0:
        reg_locs[:,0] += np.max(treat_locs[:,0])+np.max(reg_locs[:,0])
      case 1:
        reg_locsA = np.copy(reg_locs) + np.max(treat_locs[:,0])+np.max(reg_locs[:,0])
        reg_locsB = np.copy(reg_locs) + np.max(treat_locs[:,1])+np.max(reg_locs[:,1])
        reg_locs = np.vstack((reg_locsA,reg_locsB))
      case 2:
        reg_locsA = np.copy(reg_locs) + np.max(treat_locs[:,0])+np.max(reg_locs[:,0])
        reg_locsB = np.copy(reg_locs) + np.max(treat_locs[:,1])+np.max(reg_locs[:,1])
        reg_locsC = np.copy(reg_locs) + np.max(treat_locs[:,2])+np.max(reg_locs[:,2])
        reg_locs = np.vstack((reg_locsA,reg_locsB,reg_locsC))
      case 3:
        reg_locsA = np.copy(reg_locs) + np.max(treat_locs[:,0])+np.max(reg_locs[:,0])
        reg_locsB = np.copy(reg_locs) + np.max(treat_locs[:,1])+np.max(reg_locs[:,1])
        reg_locsC = np.copy(reg_locs) + np.max(treat_locs[:,2])+np.max(reg_locs[:,2])
        reg_locsD = np.copy(reg_locs) + np.min(treat_locs[:,0])+np.min(reg_locs[:,0])
        reg_locs = np.vstack((reg_locsA,reg_locsB,reg_locsC,reg_locsD))
      case _:
        reg_locs[:,0] += np.max(treat_locs[:,0])+np.max(reg_locs[:,0])
    sv_dict = {"predicted_ppl": predicted_ppl, 
               "num_sweeps": num_sweeps,
               "ppl_per_sweep": ppl_per_sweep,
               "pt_spacing": pt_spacing,
               "treat_locs": treat_locs,
               "reg_locs": reg_locs,
               }
    np.savez(treatmentDir+"treatment_steering_locations.npz",**sv_dict)
  else:
    treat_dict = np.load(treatmentDir+"treatment_steering_locations.npz")
    predicted_ppl = treat_dict["predicted_ppl"]
    num_sweeps = treat_dict["num_sweeps"]
    ppl_per_sweep = treat_dict["ppl_per_sweep"]
    pt_spacing = treat_dict["pt_spacing"]
    treat_locs = treat_dict["treat_locs"]
    reg_locs = treat_dict["reg_locs"]
    


  treatFuncs.treat_locs = treat_locs
  treatFuncs.reg_locs = reg_locs
  treatFuncs.all_locs = np.vstack((treat_locs,reg_locs))
  treatFuncs.treatment_numSteeringLocs = len(treat_locs)
  treatFuncs.treatment_numRegLocs = len(reg_locs)

  treatFuncs.desired_ppl = predicted_ppl*2
  treatFuncs.ppl_per_sweep = ppl_per_sweep
  treatFuncs.min_sweeps = num_sweeps*2

  # === detect cav rate and adjust sweeps accordingly ===

  dvmd = divmod(len(treat_locs),treatFuncs.dose_monitoring_acq_full_wf_every_nth_loc)
  treatFuncs.dose_monitoring_num_data_acq_locs = dvmd[0]+1
  if dvmd[1]:
    treatFuncs.dose_monitoring_num_data_acq_locs += 1
  t.setCavitationDetectionSettings(
      mode="init", 
      sampling_freq = treatFuncs.dose_monitoring_sampling_freq, 
      t_start=0, 
      t_end=60e-6, 
      t_bin=5e-6, 
      num_locs=treatFuncs.dose_monitoring_num_data_acq_locs)
