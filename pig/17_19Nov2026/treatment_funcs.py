"""TREATMENTFuncs: the command trees for the 17-19 Nov 2026 pig treatment.

Builds and executes everything the array runs: the respiratory-gating reference and
gate, the pressure-threshold test, dose-check acquisition, and the gated treatment
sweeps. The dylan_* and ellen_* methods are inherited from their own modules.
Run-level parameters are set in TREATMENTScript_20261117.py, which constructs this.

The receive window of the gating pulse is a constructor argument because it depends
on the target: tissue backscatter in the 28 May 2026 pig used 50 us, a water-tank
plate echo near 200 us needs about 150 us.
"""

import glob
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.signal import hilbert

from dylan_funcs import DylanFuncs
from ellen_funcs import EllenFuncs

SCRIPT_DIR = os.path.dirname(__file__)


class TREATMENTFuncs(DylanFuncs, EllenFuncs):
  def _loadOutdata(self,caller=None):
    nattempts = 0
    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
    while not(len(fnames)) and nattempts<10:
      time.sleep(0.5)
      fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
      nattempts += 1
    if not(len(fnames)):
      print(f"{caller} file found. exiting"); exit(0)
    return fnames[0]

  
  def detectCavitation_local(self,minDistance=15,minProminence=5,minWidth=8,maxWidth=45,doSave=False,pval=0,do_ac=0,loc=(0,0,0)):
    fname = self._loadOutdata(caller="detectCavitation_local")

    if not(doSave):
      os.rename(fname,self.treatmentDir+"cav_detect_wfs.npz")
      wfs0 = np.load(self.treatmentDir+"cav_detect_wfs.npz")["wfs"]
    else:
      os.rename(fname,self.treatmentDir+f"cav_detect_wfs_pval{pval}_AC{do_ac}_x{int(loc[0])}y{int(loc[1])}z{int(loc[2])}.npz")
      wfs0 = np.load(self.treatmentDir+f"cav_detect_wfs_pval{pval}_AC{do_ac}_x{int(loc[0])}y{int(loc[1])}z{int(loc[2])}.npz")["wfs"]

    npulses, nElems, nPoints = wfs0.shape
    bg = wfs0[::2].astype(np.float32)
    bg -= np.median(bg,axis=-1,keepdims=True)
    reclen = wfs0.shape[-1]
    win_size = 10
    wfs = wfs0[1::2,:,:].astype(np.float32)
    wfs -= np.median(wfs,axis=-1,keepdims=True)

    bin_width = 10
    nbins = reclen//win_size
    bin_ref = np.zeros((npulses//2,nbins))
    bin_wfs = np.zeros((npulses//2,nbins))
    bg = bg**2
    wfs = wfs**2
    for pls in range(npulses//2):
      for bn in range(nbins):
        bin_ref[pls,bn] = np.sum(bg[pls,:,bn*bin_width:(bn+1)*bin_width]) 
        bin_wfs[pls,bn] = np.sum(wfs[pls,:,bn*bin_width:(bn+1)*bin_width])

    bin_ref /= bin_ref[:,0][:,np.newaxis]
    bin_wfs /= bin_wfs[:,0][:,np.newaxis]

    cav_det = bin_wfs/bin_ref
    #plt.imshow(cav_det,aspect='auto')
    #plt.show()
    b = len(np.argwhere(np.max(cav_det,axis=-1)>100))
    print(b,cav_det,np.max(cav_det,axis=-1).shape)

    return (b/(npulses//2)) > 0.67

  def detectCavitation_localOrig(self,minDistance=15,minProminence=5,minWidth=8,maxWidth=45,doSave=False,pval=0,do_ac=0,loc=(0,0,0)):
    fname = self._loadOutdata(caller="detectCavitation_local")

    if not(doSave):
      os.rename(fname,self.treatmentDir+"cav_detect_wfs.npz")
      wfs0 = np.load(self.treatmentDir+"cav_detect_wfs.npz")["wfs"]
    else:
      os.rename(fname,self.treatmentDir+f"cav_detect_wfs_pval{pval}_AC{do_ac}_x{int(loc[0])}y{int(loc[1])}z{int(loc[2])}.npz")
      wfs0 = np.load(self.treatmentDir+f"cav_detect_wfs_pval{pval}_AC{do_ac}_x{int(loc[0])}y{int(loc[1])}z{int(loc[2])}.npz")["wfs"]

    npulses, nElems, nPoints = wfs0.shape
    background = np.median(wfs0,axis=0,keepdims=True) 
    wfs0 = wfs0 - 0*background
    wfs = wfs0 #[1:] - wfs0[0:-1]
    plt.imshow(wfs[-1,:],aspect='auto')
    plt.show()
    
    #fig = plt.figure(num=1,clear=True)
    #ax = fig.add_subplot(111)
    counts = np.zeros(npulses)
    for i in np.arange(0,npulses):
        # Median-filter across elements #
        #wfs,_,_ = getCollapseWindow(wfs0[i,:,:],np.zeros((260,3)),np.zeros(3),5e6,1482)
        wfs = wfs0[i]
        med = np.abs(hilbert(np.median(wfs,axis=0))) # [1 x npoints]
        peaks,properties = find_peaks(med,distance=minDistance,prominence=minProminence,width=[minWidth,maxWidth])
        #ax.plot(med)
        if len(peaks) > 0: # if a peak was detected
            counts[i] = 1

    #plt.pause(0.01)

    return sum(counts) > 0.67*len(counts)


  def _insertGetAndGenerateReferenceWaveformsCommands(self,saveName=None,doUpload=True):
    if doUpload and self.resp_gating_cmd0_finished:
      return
    loop_name="ref_resp_detect"
    if doUpload:
      with self.t.startLoop(name=f"{loop_name}_master",endVal=1) as parent_cmd:
        with parent_cmd.startLoop(name=f"{loop_name}_ppl_loop",endVal=self.numRefPulses) as iters:
          with iters.beginSyncCmd(name="ref_resp_cmd") as resp_cmd:
            for m in range(len(self.bg_pulse_fire_time)):
              resp_cmd.at_usec(self.bg_pulse_fire_time[m])
              resp_cmd.fireAt(loc=(self.bg_xLocs[m],self.bg_yLocs[m],self.bg_zLocs[m]), 
                              ct=self.ct_resp_gating, 
                              elements=self.bg_pulse_element_list[m])
            resp_cmd.at_usec(self.tAcq_resp_gating)
            resp_cmd.beginDataAcq(
              duration =        self.resp_gating_signal_duration,
              sampling_freq =   self.resp_gating_sampling_freq,
              gain =            self.resp_detect_gain,
              transfer_data =   "after_loop",
            )
            resp_cmd.set_prf( self.respCycleCheckinFreq_hz )
        
        # 'dummy' cmd used to signal to the host that it should identify which wf to use as reference for resp gating
        with parent_cmd.beginSyncCmd(name="identify_ref_wf_trigger") as etrig_cmd:
          for m in range(len(self.bg_pulse_fire_time)):
            etrig_cmd.at_usec(self.bg_pulse_fire_time[m])
            etrig_cmd.fireAt(loc=(self.bg_xLocs[m],self.bg_yLocs[m],self.bg_zLocs[m]), 
                             ct=self.ct_resp_gating, elements=self.bg_pulse_element_list[m])
          etrig_cmd.at_usec(self.tAcq_resp_gating)
          etrig_cmd.beginDataAcq(
            duration =                    self.resp_gating_signal_duration,
            sampling_freq =               self.resp_gating_sampling_freq,
            gain =                        self.resp_detect_gain,
            transfer_data =               "now",
            host_data_ops =   self.hostDataProcFuncs["identifyRefWf"],
          )
          etrig_cmd.set_prf(self.respCycleCheckinFreq_hz)

    print("executing resp gating stuff")
    self.t.executeCommand(f"{loop_name}_master")
    print('here')
    print(SCRIPT_DIR)
    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
    if saveName:
      os.rename(fnames[0],self.treatmentDir+saveName)
    else:
      os.remove(fnames[0])
    print('done getting ref wf')
    self.resp_gating_cmd0_finished = True

  def _insertCoalescencePulses(self,parent_cmd=None,parent_name='',loc=0,pressure=0,burst_count=0,burst_prf=0,main_prf=500,wac=True):
    if parent_cmd is None:
      parent_cmd = self.t
    with parent_cmd.beginSyncCmd(name=f"{parent_name}_coalesce_pulse") as cp:
      cp.fireAt(
          loc=loc,
          pressure=pressure*0.11,
          elements=np.arange(0,self.t.nEls,3,dtype=int),
          burst_count=burst_count,
          burst_prf=burst_prf)
      cp.set_prf( burst_prf/burst_count )
    new_prf = 1/(1/main_prf - burst_count/burst_prf)
    return new_prf

  def _modifyCoalescencePulses(self,parent_name='',loc=0,pressure=0,burst_count=0,burst_prf=0,main_prf=500,wac=True):
    with self.t.modifySyncCmd(name=f"{parent_name}_coalesce_pulse",clear_all=0,update_prf=0) as cp:
      cp.fireAt(
          loc=loc,
          pressure=pressure*0.11,
          elements=np.arange(0,self.t.nEls,3,dtype=int),
          burst_count=burst_count,
          burst_prf=burst_prf)
      cp.set_prf( burst_prf/burst_count )
    new_prf = 1/(1/main_prf - burst_count/burst_prf)
    return new_prf

  def detectRespiratoryMotion(self,parent_cmd,parent_name='',check_every=25,name_suffix=''):
    """Insert the respiratory gate: a while loop of interrogation pulses that holds
    the program until the host reports no motion.

    The gate only runs on iterations of `parent_name` whose index is a multiple of
    `check_every`; every other iteration skips it and fires ungated. Each open check
    costs one interrogation period (10 ms) plus the host reply.

    :param parent_cmd: command the gate is added to
    :param parent_name: name of the loop whose index decides when the gate runs
    :type parent_name: str
    :param check_every: gate on every Nth iteration of `parent_name`; 1 gates every one
    :type check_every: int >= 1
    :param name_suffix: appended to the gate's loop and command names; needed when
      several gates share one `parent_name`, since names must be unique
    :type name_suffix: str
    :returns: None
    """
    resp_detect_cond = self.t.condNotModulo(parent_name,check_every)
    parent_name = parent_name + name_suffix
    cond2 = self.t.condUserFlagIsSet(flag_num=1,init_flag_on_loop_entry=1)
    resp_conds = self.t.condAnd([resp_detect_cond,cond2])
    loop_name="active_resp_detect"
    with parent_cmd.beginWhileLoop(name=f"{loop_name}_loop"+parent_name,conds=resp_conds,maxIters=1e9) as resp_detect_loop:
      with resp_detect_loop.beginSyncCmd(name="resp_check_cmd"+parent_name) as resp_cmd:

        for m in range(len(self.bg_pulse_fire_time)):
          resp_cmd.at_usec(self.bg_pulse_fire_time[m])
          resp_cmd.fireAt(
            loc =       (self.bg_xLocs[m],self.bg_yLocs[m],self.bg_zLocs[m]),
            ct =        self.ct_resp_gating, 
            elements =  self.bg_pulse_element_list[m]
          )
        resp_cmd.at_usec(self.tAcq_resp_gating)
        resp_cmd.beginDataAcq(
          duration =                    self.resp_gating_signal_duration,
          sampling_freq =               self.resp_gating_sampling_freq,
          gain =                        self.resp_detect_gain,
          transfer_data =               "now",
          ch_data_ops =                 [6,],
          board_data_ops =              [0,],
          return_data_type =            "ch_vals,board_val",
          host_data_ops =   self.hostDataProcFuncs["detectRespMotionFast"],
        )
        resp_cmd.breakLoopIf(
          loop_name =         f"{loop_name}_loop"+parent_name,
          breaker =           "user",
          break_conds =       0x07,
          unset_flag_conds =  0x70,
          flag_num =          1
        )
        resp_cmd.set_prf(100)



  def modPressureThresholdCmd(self,cmdName,prange,loc=(0,0,0),do_ac=0):
    print("MOD PRESSURE")
    for tp in prange:
      print("MOD PRESSURE",tp)
      qct_tmp = self.t.queryChargeTime(ps_voltage=self.ps_voltage,pressure=tp,loc=loc)
      qfp_bg = self.t.queryFocalPressure(ps_voltage=self.ps_voltage,ct=qct_tmp.ct*0.5,loc=loc)
      bg_pressure =  20 
      double_prf = self.dose_monitoringPRF
      
      with self.t.modifySyncCmd(name=cmdName+"_bg",clear_all=0,do_fast_modify=0) as treat_cmd:
        treat_cmd.fireAt( 
          loc =             loc,
          pressure =        20
        ) 
        treat_cmd.beginDataAcq(
          duration =            450e-6,
          sampling_freq =       5e6,
          transfer_data =       "after_loop",
          start_wrt_nuc =       -75e-6,
          match_firing_phase =  2,
          gain =                self.ref_fg_gain,
        )
        treat_cmd.set_prf( self.pthresh_cmd_prf )

      with self.t.modifySyncCmd(name=cmdName,clear_all=0,do_fast_modify=0) as treat_cmd:
        treat_cmd.fireAt( 
          loc =             loc,
          pressure =        tp
        ) 
        treat_cmd.beginDataAcq(
          duration =            450e-6,
          sampling_freq =       5e6,
          transfer_data =       "after_loop",
          start_wrt_nuc =       -75e-6,
          match_firing_phase =  2,
          gain =                self.ref_fg_gain,
        )
        treat_cmd.set_prf( self.pthresh_cmd_prf )

      print("EXECUTING")
      self.t.executeCommand(f"pthresh_ppl_loop",enable_status_report_on_timeout=True)
      print("DONE EXEC")
      cav_detected = self.detectCavitation_local(doSave=True,pval=tp,do_ac=do_ac,loc=loc)
      print(f"current pressure: {np.round(tp,2)}MPa")
      print(f"\tcav detected: {cav_detected}")
      if cav_detected:
        return tp
    return 0


  def testPressureThreshold(self,test_pressure=0,loc=(-3,-3,0),do_ac=0):
    loop_name = "pthresh"
    self.pthresh_cmd_prf = self.dose_monitoringPRF
    if not(self.pthresh_started):
      self.pthresh_started = True
      self._insertGetAndGenerateReferenceWaveformsCommands()

      npls = 100
      with self.t.startLoop(name=f"{loop_name}_ppl_loop", endVal=npls) as ac_loop:
        self.detectRespiratoryMotion(
          parent_cmd =        ac_loop,
          parent_name =       f"{loop_name}_ppl_loop"
        )
        self.pthresh_cmd_prf = self._insertCoalescencePulses(
          parent_cmd = ac_loop,
          parent_name = f"{loop_name}_ppl_loop0",
          loc = loc,
          pressure = 5,
          burst_count = 6,
          burst_prf = 6e3,
          main_prf = self.dose_monitoringPRF
        )
        with ac_loop.beginSyncCmd(name=f"{loop_name}_test_bg") as treat_cmd:
          treat_cmd.fireAt( 
            loc =             loc, 
            pressure =        20
          ) 
          treat_cmd.beginDataAcq(
            duration =            450e-6,
            sampling_freq =       5e6,
            start_wrt_nuc =       -75e-6,
            transfer_data =       "after_loop",
            match_firing_phase =  2,
            gain =                self.ref_fg_gain,
          )
          treat_cmd.set_prf( self.pthresh_cmd_prf )

        self.pthresh_cmd_prf = self._insertCoalescencePulses(
          parent_cmd = ac_loop,
          parent_name = f"{loop_name}_ppl_loop1",
          loc = loc,
          pressure = 5,
          burst_count = 6,
          burst_prf = 6e3,
          main_prf = self.dose_monitoringPRF
        )
        with ac_loop.beginSyncCmd(name=f"{loop_name}_test") as treat_cmd:
          treat_cmd.fireAt( 
            loc =             loc, 
            pressure =        test_pressure[0]
          ) 
          treat_cmd.beginDataAcq(
            duration =            450e-6,
            sampling_freq =       5e6,
            transfer_data =       "after_loop",
            start_wrt_nuc =       -75e-6,
            match_firing_phase =  2,
            gain =                self.ref_fg_gain,
          )
          treat_cmd.set_prf( self.pthresh_cmd_prf )
    pthresh = self.modPressureThresholdCmd(f"{loop_name}_test",test_pressure,loc=loc,do_ac=do_ac)
    return pthresh
    


  def treatmentCmd_fullDataAcq(self,pcmd=None,pname=None):
    double_prf = self.treatmentPRF
    if self.do_coalesce:
      double_prf = self._insertCoalescencePulses(
        parent_cmd =    pcmd,
        parent_name =   f"{pname}_cmd_data_acq_fg",
        loc =           f"{pname}_locs_loop",
        pressure =      self.treatment_pressure,
        burst_count =   6,
        burst_prf =     6e3,
        main_prf =      self.treatmentPRF
      )
    with pcmd.beginSyncCmd(name=f"{pname}_cmd_data_acq_fg") as treat_cmd:
      treat_cmd.fireAt( 
        loc =                 f"{pname}_locs_loop", 
        pressure =            self.treatment_pressure
      )
      #treat_cmd.at_usec(150)
      treat_cmd.beginDataAcq(
        duration =                    self.dose_monitoring_signal_duration,
        sampling_freq =               self.dose_monitoring_sampling_freq,
        gain =                        12,#"from_cmd: auto_gain_treat_cmd",
        transfer_data =               ["now","after_loop"],
        match_firing_phase =          2,
        start_wrt_nuc =               self.dose_monitoring_start_wrt_nuc,
        ch_data_ops =                 [14,],
        board_data_ops =              [6,],
        return_data_type =            "ch_vals,board_val",
        host_data_ops =   self.hostDataProcFuncs["detectCavitationFast"],
      )
      treat_cmd.set_prf( double_prf )


  def treatmentCmd_noDataAcq(self,pcmd=None,pname=None):
    double_prf = self.treatmentPRF
    if self.do_coalesce:
      double_prf = self._insertCoalescencePulses(
        parent_cmd =    pcmd,
        parent_name =   f"{pname}_cmd_data_acq_fg",
        loc =           f"{pname}_locs_loop",
        pressure =      self.treatment_pressure,
        burst_count =   6,
        burst_prf =     6e3,
        main_prf =      self.treatmentPRF
      )
    with pcmd.beginSyncCmd(name=f"{pname}_timing_only_fg") as treat_cmd:
      treat_cmd.fireAt( 
        loc =                 f"{pname}_locs_loop", 
        pressure =            self.treatment_pressure
      )
      treat_cmd.set_prf( double_prf )


  def treatmentCmd_registrationLesions(self,pname=None):
    with self.t.startLoop( name = f"{pname}_reg_lesion_ppl_loop" , endVal = 30) as ppl_loop:
      with ppl_loop.startLoop( name=f"{pname}_reg_lesion_locs_loop", startVal=self.treatment_numSteeringLocs,
          endVal=self.treatment_numSteeringLocs+self.treatment_numRegLocs) as reg_loop:
        self.detectRespiratoryMotion(
          parent_cmd =            reg_loop,
          parent_name =           f"{pname}_reg_lesion_locs_loop"
        )
        with reg_loop.beginSyncCmd(name=f"{pname}_reg_no_acq_cmd") as reg_cmd:
          reg_cmd.fireAt(
            loc =                 f"{pname}_reg_lesion_locs_loop",
            pressure =            self.treatment_pressure
          )
          reg_cmd.set_prf( self.treatmentPRF )


  def doRespGatedTreatment_All(self):
    loop_name="treatment"  
    if not(self.steering_locs_uploaded):
      self.t.uploadSteeringLocs(self.all_locs)
    self._insertGetAndGenerateReferenceWaveformsCommands()
    
    with self.t.startLoop(name=f"{loop_name}_locs_loop", endVal=self.treatment_numSteeringLocs) as locs_loop:
      self.detectRespiratoryMotion(
        parent_cmd =              locs_loop,
        parent_name =             f"{loop_name}_locs_loop"
      )
      
      acq_subcond1 = self.t.condNotModulo( f"{loop_name}_locs_loop" , self.dose_monitoring_acq_full_wf_every_nth_loc )
      acq_subcond2 = self.t.condEquals( f"{loop_name}_locs_loop" , (len(self.treat_locs)-1) )
      acq_cond = self.t.condOr([acq_subcond1,acq_subcond2])
      with locs_loop.beginIf( name = f"{loop_name}_dataAcqCond" , conds = acq_cond ) as data_acq_cmd:
        self.treatmentCmd_fullDataAcq( pcmd = data_acq_cmd , pname = loop_name )
        
      with locs_loop.beginElse( name = f"{loop_name}_acq_timing_only" ) as no_acq_cmd:
        self.treatmentCmd_noDataAcq( pcmd = no_acq_cmd , pname = loop_name )
    
    self.treatmentCmd_registrationLesions( pname = loop_name )
    
    fnames = glob.glob(f"{self.treatmentDir}resp_gated_treatment_data_sweep*")
    self.cur_sweep_num = len(fnames)
    pctCav = 0
    for fname in fnames:
      pcav = int(fname.split("pct")[1].split(".npz")[0])
      if pcav > pctCav:
        pctCav = pcav
    self.applied_ppl = self.desired_ppl * (pctCav/100)

    while ( self.cur_sweep_num < self.min_sweeps ) or ( self.applied_ppl < self.desired_ppl ):
      if self.syncBrokeFlag.value:
        self._insertGetAndGenerateReferenceWaveformsCommands( doUpload = False )
      self.t.executeCommand(f"{loop_name}_locs_loop")
      fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
      pct_cav = (self.cavDetectedCount.value/self.dose_monitoring_num_data_acq_locs)
      self.cavDetectedCount.value = 0
      self.applied_ppl += ( self.ppl_per_sweep * pct_cav )
      pctCav = int(np.rint(100*self.applied_ppl/self.desired_ppl))
      os.rename(fnames[0],f"{self.treatmentDir}resp_gated_treatment_data_sweep{self.cur_sweep_num}_pct{pctCav}.npz")
      self.cur_sweep_num += 1
    
    self.t.executeCommand(f"{loop_name}_reg_lesion_ppl_loop")


  def refCavDetectCmd(self,pcmd=None,pname=None):
    double_prf = self.treatmentPRF
    if self.do_coalesce:
      double_prf = self._insertCoalescencePulses(
        parent_cmd = pcmd,
        parent_name = f"{pname}_cmd_data_acq_fg",
        loc = f"{pname}_locs_loop",
        pressure = self.treatment_pressure,
        burst_count = 6,
        burst_prf = 6e3,
        main_prf = self.treatmentPRF
      )
    with pcmd.beginSyncCmd(name=f"{pname}_cmd_data_acq_fg") as treat_cmd:
      treat_cmd.fireAt( 
        loc =                 f"{pname}_locs_loop", 
        pressure =            15
      )
      #treat_cmd.at_usec(150)
      treat_cmd.beginDataAcq(
        duration =            self.dose_monitoring_signal_duration,
        sampling_freq =       self.dose_monitoring_sampling_freq,
        gain =                12,#"from_cmd: auto_gain_treat_cmd",
        match_firing_phase =  2,
        start_wrt_nuc =       self.dose_monitoring_start_wrt_nuc,
        ch_data_ops =         [13,],
        board_data_ops =      [6,],
      )
      treat_cmd.set_prf( double_prf )


  def acquireCavDetectRef_All(self):
    loop_name="cav_detect_ref"  
    if not(self.steering_locs_uploaded):
      self.t.uploadSteeringLocs(self.all_locs)
    self._insertGetAndGenerateReferenceWaveformsCommands()
    
    with self.t.startLoop(name=f"{loop_name}_locs_loop", endVal=self.treatment_numSteeringLocs) as locs_loop:
      self.detectRespiratoryMotion(
        parent_cmd =              locs_loop,
        parent_name =             f"{loop_name}_locs_loop"
      )
      
      acq_subcond1 = self.t.condNotModulo( f"{loop_name}_locs_loop" , self.dose_monitoring_acq_full_wf_every_nth_loc )
      acq_subcond2 = self.t.condEquals( f"{loop_name}_locs_loop" , (len(self.treat_locs)-1) )
      acq_cond = self.t.condOr([acq_subcond1,acq_subcond2])
      with locs_loop.beginIf( name = f"{loop_name}_dataAcqCond" , conds = acq_cond ) as data_acq_cmd:
        self.refCavDetectCmd( pcmd = data_acq_cmd , pname = loop_name )
    
    self.t.executeCommand(f"{loop_name}_locs_loop")
    


  def doAutoGain(self):
    self._insertGetAndGenerateReferenceWaveformsCommands()
    loop_name = "auto_gain"
    with self.t.startLoop(name=f"{loop_name}_ppl_loop", endVal=100) as ppl_loop:
      self.detectRespiratoryMotion(
        parent_cmd =          ppl_loop,
        parent_name =         f"{loop_name}_ppl_loop")

      if self.do_coalesce:
        double_prf = self._insertCoalescencePulses(
          parent_cmd = ppl_loop,
          parent_name = f"{loop_name}_treat_cmd",
          loc = (0,0,0),
          pressure = self.treatment_pressure,
          burst_count = 6,
          burst_prf = 6e3,
          main_prf = self.dose_monitoringPRF
        )

      with ppl_loop.beginSyncCmd(name=f"{loop_name}_treat_cmd") as treat_cmd:
        treat_cmd.fireAt( 
          loc =               self.pressure_test_loc, 
          pressure =          self.treatment_pressure 
        )
        #treat_cmd.at_usec(150)
        treat_cmd.beginDataAcq(
          duration =          self.dose_monitoring_signal_duration,
          sampling_freq =     self.dose_monitoring_sampling_freq,
          match_firing_phase =  2,
          start_wrt_nuc =       self.dose_monitoring_start_wrt_nuc,
          gain =              'auto',
          transfer_data = 'now',
        )
        treat_cmd.set_prf( double_prf )

    self.t.executeCommand(f"{loop_name}_ppl_loop")
    self.t.setRcvDcOffsetVals(mode="from_sync_cmd", cmd_name=f"{loop_name}_treat_cmd")


  def getPreTreatment27PtDoseCheckData_RespGated_PerPtTransfer(self,is_ref_wf=False):
    self._insertGetAndGenerateReferenceWaveformsCommands()
    loop_name = f"{'ref_' if is_ref_wf else ''}dose"
    double_prf = self.dose_monitoringPRF
    loop_end_val = 10 if is_ref_wf else self.doseTest_PulsesPerLoc
    with self.t.startLoop(name=f"{loop_name}_ppl_loop", endVal=loop_end_val) as ppl_loop:
      self.detectRespiratoryMotion(
        parent_cmd =          ppl_loop,
        parent_name =         f"{loop_name}_ppl_loop")

      if self.do_coalesce:
        double_prf = self._insertCoalescencePulses(
          parent_cmd = ppl_loop,
          parent_name = f"{loop_name}_treat_cmd",
          loc = (0,0,0),
          pressure = self.treatment_pressure,
          burst_count = 6,
          burst_prf = 6e3,
          main_prf = self.dose_monitoringPRF
        )

      with ppl_loop.beginSyncCmd(name=f"{loop_name}_treat_cmd") as treat_cmd:
        treat_cmd.fireAt( 
          loc =               (0,0,0), 
          pressure =          self.treatment_pressure 
        )
        #treat_cmd.at_usec(150)
        treat_cmd.beginDataAcq(
          duration =            self.dose_monitoring_signal_duration,
          sampling_freq =       self.dose_monitoring_sampling_freq,
          match_firing_phase =  2,
          start_wrt_nuc =       self.dose_monitoring_start_wrt_nuc,
          gain =                12,#"from_cmd: auto_gain_treat_cmd",
          transfer_data =       f"after_loop",
        )
        treat_cmd.set_prf( double_prf )

    fnames = glob.glob(f"{self.treatmentDir}27pt_dose_check_{'ref_' if is_ref_wf else ''}data_loc*")
    for locN in range(len(fnames),len(self.dose_xyz)):
      if locN and not(locN % 5):
        self._insertGetAndGenerateReferenceWaveformsCommands( doUpload = False )
      double_prf = self._modifyCoalescencePulses(
        parent_name = f"{loop_name}_treat_cmd",
        loc=self.dose_xyz[locN],
        pressure=self.treatment_pressure,
        burst_count=6,
        burst_prf=6e3,
        main_prf=self.dose_monitoringPRF
      )
      with self.t.modifySyncCmd(name=f"{loop_name}_treat_cmd", clear_all=0, do_fast_modify=0) as cmd:
        if is_ref_wf:
          cmd.fireAt(loc=self.dose_xyz[locN], pressure=self.treatment_pressure/3)
        else:
          cmd.fireAt(loc=self.dose_xyz[locN], pressure=self.treatment_pressure)

      print('\ttrying to execute')
      self.t.executeCommand(f"{loop_name}_ppl_loop")
      fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
      if is_ref_wf:
        os.rename(fnames[0],self.treatmentDir+"27pt_dose_check_ref_data_loc"+str(locN)+".npz")
      else:
        os.rename(fnames[0],self.treatmentDir+"27pt_dose_check_data_loc"+str(locN)+".npz")



  def __init__(self,t,treatmentDir,cav_pressure=0,resp_gating_t_acq=50,resp_gating_duration=100e-6):
    self.t = t
    self.hostDataProcFuncs = self.t.hostDataProcFuncs

    self.treatmentDir = treatmentDir

    ### remove resp gating background signal file from previous experiments from root directory
    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
    if len(fnames)==1:
      for fname in fnames:
        os.remove(fname)
    elif len(fnames) > 1:
      print("RECEIVED DATA FROM PREVIOUS COMMANDS FOUND IN THE ROOT DIRECTORY")
      exit()

    self.resp_gating_cmd0_finished = False
    self.steering_locs_uploaded = False
    self.pthresh_started = False

    self.ref_bg_gain = 12
    self.ref_fg_gain = 6
    #########################################################
    ### TREATMENT PARAMETERS
    #########################################################
    self.dose_monitoring_sampling_freq = 5e6
    self.dose_monitoring_signal_duration = 450e-6
    self.dose_monitoring_tonly_signal_duration = 250e-6
    self.dose_monitoring_background_gain = 12
    self.dose_monitoring_foreground_gain = 12
    self.dose_monitoring_tAcq0 = 140e-6
    self.dose_monitoring_acq_full_wf_every_nth_loc = 25
    self.dose_monitoring_pre_treatment_ref_gain = 0
    self.dose_monitoring_start_wrt_nuc = -30e-6
    self.dose_monitoring_num_data_acq_locs = 1
    self.ppl_per_sweep = 1
    self.min_sweeps = 1
    self.cur_sweep_num = 0
    self.desired_ppl = 1
    self.applied_ppl = 0

    self.treatment_PulsesPerLoc = 1
    self.treatmentPRF = 500 # 2ms
    self.cav_pressure = cav_pressure
    self.treatment_pressure = self.cav_pressure*1.1
    self.treatment_pressure_headroom = 1.3
    self.bg_pulse_pressure = 0.5*self.treatment_pressure

    self.do_coalesce = True

    #########################################################
    ### RESPIRATORY CYCLE INTERROGATION PULSE PARAMETERS
    #########################################################
    self.resp_gating_sampling_freq = 5e6
    self.resp_gating_signal_duration = resp_gating_duration
    self.tAcq_resp_gating = resp_gating_t_acq
    self.ct_resp_gating = 0.4e-6

    self.respCycleTime_sec = 4.3
    self.numRespCyclesToAcquire = 4
    self.respCycleCheckinFreq_hz = 10
    self.numRefPulses = int(np.ceil(self.respCycleTime_sec*self.numRespCyclesToAcquire*self.respCycleCheckinFreq_hz))
    
    ### FOR SYNCING WITH US VIDEO
    self.numRespCyclesToAcquireMonitoring = 4
    self.respCycleCheckinFreqMonitoring_hz = 10
    self.numRefPulses_monitoring = int(np.ceil(self.respCycleTime_sec*self.numRespCyclesToAcquireMonitoring*self.respCycleCheckinFreqMonitoring_hz))

    # split up elements into groups and have them fire at different times and 
    # to different locations to generate an incoherent background signal
    self.bg_pulse_fire_time = np.array([0,0.2,0.3,0.5,0.7,1.1,1.3,1.7])*0.5e6/700e3
    self.bg_xLocs = np.array([0,-3,3,-5,5,-7,7,-11])
    self.bg_yLocs = np.array([0,-11,11,-5,5,-3,3,7])
    self.bg_zLocs = np.array([0,-5,5,-7,7,-5,5,3])
    self.bg_pulse_element_list = []
    for m in range(len(self.bg_pulse_fire_time)):
      self.bg_pulse_element_list.append(np.arange(m,260,8,dtype=int))

    self.resp_detect_gain = 6

    self.pressure_test_loc = np.array([0,0,5])

    #########################################################
    ### PRE-TREATMENT DISCRETE DOSE MONITORING PARAMS
    #########################################################
    self.doseTest_PulsesPerLoc = 300
    self.doseTest_numSteeringLocs = 27
    self.dose_monitoringPRF = 500
    xyz = np.zeros((27,3))
    m = 0
    for x in np.arange(-7.5,7.6,7.5):
      for y in np.arange(-7.5,7.6,7.5):
        for z in np.arange(-7.5,7.6,7.5):
          xyz[m,:] = [x,y,z]
          m+=1

    r = np.sqrt(np.sum(xyz**2,axis=1))
    rIdx = np.argsort(r)
    self.dose_xyz = xyz[rIdx]


    self.plsN = 0
