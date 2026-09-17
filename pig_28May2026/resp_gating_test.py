
import time
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.signal import hilbert
from PyQt5 import QtWidgets, QtCore
import glob
import numpy.linalg as la
from histotripsy.utils.constants import COLORS
from histotripsy.utils.TPAM import getCollapseWindow
import multiprocessing 

import pyqtgraph as pg


from histotripsy.server import arrayServer
from histotripsy.utils.dataProc import (
  WaveformPlotter, BasicPlotter, PAMPlotter)

from histotripsy.utils.steeringGenerators import HCP
from histotripsy.utils.enumDefs import *

SCRIPT_DIR = os.path.dirname(__file__)



class DATAProcFuncs(BasicPlotter):
    def identifyRefWf(self):
        refRespDataWfs = np.load(self.cSavedFileName)["wfs"][:,self.dataProc.rcvIdx,:]
        numRefPulses = refRespDataWfs.shape[0]
        motion_detect_std_threshold = 4

        wfsSumAmp = np.zeros(numRefPulses)
        tMax = np.zeros(numRefPulses)
        for plsN in range(numRefPulses):
            wfsSumAmp[plsN] = np.sum((refRespDataWfs - refRespDataWfs[plsN])**2)
        
        refRespWfNum = np.argmin(wfsSumAmp)
        self.refRespWf = np.copy(refRespDataWfs[refRespWfNum])
        # print(f"Ref wfs {self.refRespWf[:8, 0]}, {self.refRespWf[:8, 100]}")
        cycleAmps = np.zeros(numRefPulses)
        for g in range(numRefPulses):
            cycleAmps[g] = np.sum((self.refRespWf-refRespDataWfs[g])**2)
        
        cycleAmps = np.delete(cycleAmps,refRespWfNum)
        midVal = np.mean(cycleAmps)
        
        threshVals_mean = [np.mean(cycleAmps[cycleAmps<midVal]),np.mean(cycleAmps[cycleAmps>midVal])]
        threshRange = [np.std(cycleAmps[cycleAmps<midVal]),np.std(cycleAmps[cycleAmps>midVal])]
        self.threshVals = np.zeros((2,2))
        self.threshVals[0,0] = threshVals_mean[0]-threshRange[0]*motion_detect_std_threshold
        self.threshVals[0,1] = threshVals_mean[0]+threshRange[0]*motion_detect_std_threshold
        self.threshVals[1,0] = threshVals_mean[1]-threshRange[1]*motion_detect_std_threshold
        self.threshVals[1,1] = threshVals_mean[1]+threshRange[1]*motion_detect_std_threshold
        self.respMotionDetected = 1
        reclen = self.refRespWf.shape[-1]

        self.dataProc.setLongtermRefWf(0,refRespWfNum,reclen)
        self.curIdx = 0
        self.tLast = np.ones(430)*2
        self.syncBrokeFlag.value = 0

        #w = SecondaryWindow()
        #w.win.show()

        #self.motion_detect_std_threshold = 2
        #loop = QtCore.QEventLoop()
        #w.plotData(self.refRespDataWfs,self.dataProc.rcvIdx,self.motion_detect_std_threshold)
        #w.win.closeEvent = lambda event: loop.quit()
        #loop.exec()

        #self.refRespWf = w.refRespWf
        #self.threshVals = w.threshVals
        #self.respMotionDetected = 1
        #reclen = self.refRespWf.shape[-1]

        #self.refRespWfNum = w.refRespWfNum
        #self.dataProc.setLongtermRefWf(0,self.refRespWfNum,reclen)
        #self.curIdx = 0
        #self.tLast = np.ones(430)*2
        #self.syncBrokeFlag.value = 0


    def detectRespMotion(self):
        wfsSumAmp = np.sum((self.dataProc.data[self.dataProc.rcvIdx] - self.refRespWf)**2)
        # print(wfsSumAmp,self.threshVals)
        if ( wfsSumAmp < self.threshVals[1,0] ):# and ( wfsSumAmp > self.threshVals[0,0] ):
            print("\n-----------------\n")
            self.respMotionDetected = 0
        else:
            print("\n+++++++++++++++++\n")
            self.respMotionDetected = 1


    def detectRespMotionFast(self):
        wfsSumAmp = 0
        for bdn in range(33):
            cpr = self.dataProc.cliProcResults[bdn]
            wfsSumAmp += cpr.f[8]
        #print(wfsSumAmp,self.threshVals)#wfsSumAmp/self.threshVals[1,0])
        self.respMotionDetected = 0 if ( wfsSumAmp < self.threshVals[1,0] ) else 1
        self.tLast[(self.curIdx % len(self.tLast))] = not(self.respMotionDetected)*2 # interrogation pulses are launched half as often when no motion is detected, this balances the counter variables
        self.curIdx += 1
        color = COLORS.FAIL if self.respMotionDetected else COLORS.OKGREEN
        sflag = np.round(100*np.sum(self.tLast)/len(self.tLast),2)
        print(f"{color}{17*('-' if self.respMotionDetected else '+')}{COLORS.ENDC}, sflag: {sflag}",end="\r")
        if not(self.syncBrokeFlag.value):
            self.syncBrokeFlag.value = ((np.sum(self.tLast)/len(self.tLast)) < 0.05)
        return wfsSumAmp


    def detectRespMotionFastTimeStamp(self):
        wfsSumAmp = self.detectRespMotionFast()
        self.respDetectTs[self.respDetectPls,0] = time.time()
        self.respDetectTs[self.respDetectPls,1] = wfsSumAmp
        self.respDetectTs[self.respDetectPls,2] = self.respMotionDetected
        self.respDetectPls += 1

        if (self.respDetectPls == self.numRefPulses_monitoring):
            np.save("timeStampedRespDetectResults.npy",self.respDetectTs)


    def detectRespMotionFastTimeStampCavPulse(self):
        self.respDetectTs[self.respDetectPls,0] = time.time()
        self.respDetectTs[self.respDetectPls,1] = 0
        self.respDetectTs[self.respDetectPls,2] = -1
        self.respDetectPls += 1

        if (self.respDetectPls == self.numRefPulses_monitoring):
            np.save("timeStampedRespDetectResults.npy",self.respDetectTs)
      


    def onDataProcRes(self):
        cpr = self.dataProc.cliProcResults[0].host_data_ops
        if cpr in [self.hostDataProcFuncs["detectRespMotionFast"]]:
            self.dataProcFuncGroups[cpr]()
            if self.dataProc.checkBreakUnsetLoopFlags() and not(self.respMotionDetected):
                self.dataProc.sendBreakUnsetReply()
        elif cpr in [self.hostDataProcFuncs["detectRespMotionFastTimeStamp"],
                    self.hostDataProcFuncs["detectRespMotionFastTimeStampCavPulse"]]:
            self.dataProcFuncGroups[cpr]()
        else:
            print("ERROR onDataProcRes")

        return True


    def onData(self):
        if len(self.dataProc.headers) == 1:
            return
        cpr = self.dataProc.commandSyncHeader[0].host_data_ops
        if cpr in [self.hostDataProcFuncs["identifyRefWf"], self.hostDataProcFuncs["detectRespMotion"]]:
            if self.dataProc.checkIfServerReplyRequired():
                self.dataProcFuncGroups[cpr]()
            if self.doPlot:
                self.dataProc.data[self.dataProc.rcvIdx,:] -= self.refRespWf
            if self.dataProc.checkBreakUnsetLoopFlags() and not(self.respMotionDetected):
                self.dataProc.sendBreakUnsetReply()

            if self.doPlot:
                print(np.min(self.dataProc.data[self.dataProc.rcvIdx,:]),np.max(self.dataProc.data[self.dataProc.rcvIdx,:]))
                super(DATAProcFuncs, self).onData()

        if True:
            print(np.min(self.dataProc.data[self.dataProc.rcvIdx,:]),np.max(self.dataProc.data[self.dataProc.rcvIdx,:]))
            super(DATAProcFuncs, self).onData()


    def onDone(self):
        print("done plotter override!")
        self.waitForDoneAccept()


    def __init__(self, doPlot=0, treatmentDir=None, syncBrokeFlag=None, *args, **kwargs):
        BasicPlotter.__init__(self, *args, **kwargs)
        self.syncBrokeFlag = syncBrokeFlag

        self.dataProcFuncGroups = (self.identifyRefWf,self.detectRespMotion,self.detectRespMotionFast,self.detectRespMotionFastTimeStamp,
                self.detectRespMotionFastTimeStampCavPulse)
    
        self.treatmentDir = treatmentDir
        self.doPlot = doPlot
        self.respMotionDetected = 1
        self.vmin=-2048
        self.vmax=2047
        self.respCycleTime_sec = 4.3
        self.numRespCyclesToAcquireMonitoring = 1
        self.respCycleCheckinFreqMonitoring_hz = 10
        self.numRefPulses_monitoring = int(np.ceil(self.respCycleTime_sec*self.numRespCyclesToAcquireMonitoring*self.respCycleCheckinFreqMonitoring_hz))
        self.respDetectPls = 0
        self.respDetectTs = np.zeros((self.numRefPulses_monitoring,3))
        
        self.hostDataProcFuncs = { "identifyRefWf" : 0,
                    "detectRespMotion": 1,
                    "detectRespMotionFast": 2,
                    "detectRespMotionFastTimeStamp" : 3,
                    "detectRespMotionFastTimeStampCavPulse" : 4,
                    "no_ops" : 5}
        for key, value in kwargs.items():
            if "doPlot" in key:
                self.doPlot = value



class TREATMENTFuncs():

    def treatmentCmd_fullDataAcq(self,pcmd=None,pname=None):
        '''
            1) SYNC 1
                a) fire: 1/2 amplitude pulse
                b) recv: gain = bg_gain
            2) SYNC 2
                a) fire: full amplitude pulse
                b) recv: gain = bg_gain - 6dB
                - subtract bg_sig from cur_sig
                - transfer full sig after loop
        '''
        with pcmd.beginSyncCmd(name=f"{pname}_cmd_data_acq_bg") as treat_cmd:
            if self.ac_delays is not None:
                treat_cmd.setAberrationCorrectionDelays(self.ac_delays)
            treat_cmd.fireAt( 
                loc =                 f"{pname}_locs_loop", 
                pressure =            self.bg_pulse_pressure
            )
            treat_cmd.at_sec( self.dose_monitoring_tAcq0 )
            treat_cmd.beginDataAcq(
                duration =            self.dose_monitoring_signal_duration,
                sampling_freq =       self.dose_monitoring_sampling_freq,
                gain =                self.dose_monitoring_background_gain
            )
            treat_cmd.set_prf( self.treatmentPRF*2 )
        with pcmd.beginSyncCmd(name=f"{pname}_cmd_data_acq_fg") as treat_cmd:
            if self.ac_delays is not None:
                treat_cmd.setAberrationCorrectionDelays(self.ac_delays)
            treat_cmd.fireAt( 
                loc =                 f"{pname}_locs_loop", 
                pressure =            20# TODO JOSEPH remove self.treatment_pressure
            )
            treat_cmd.at_sec( self.dose_monitoring_tAcq0 )
            treat_cmd.beginDataAcq(
                duration =            self.dose_monitoring_signal_duration,
                sampling_freq =       self.dose_monitoring_sampling_freq,
                gain =                self.dose_monitoring_foreground_gain,
                fpga_ops =            1,
                transfer_data =       "after_loop"
            )
            treat_cmd.set_prf( self.treatmentPRF*2 )    

    def treatmentCmd_timeOnlyDataAcq(self,pcmd=None,pname=None):
        '''
        1) SYNC 1
            a) fire: 1/2 amplitude pulse
            b) recv: gain = bg_gain
        2) SYNC 2
            a) fire: full amplitude pulse
            b) recv: gain = bg_gain - 6dB
            - subtract bg_sig from cur_sig
            - store ONLY peak timing info to transfer later
        '''
        with pcmd.beginSyncCmd(name=f"{pname}_timing_only_bg") as treat_cmd:
            if self.ac_delays is not None:
                treat_cmd.setAberrationCorrectionDelays(self.ac_delays)
            treat_cmd.fireAt( 
                loc =                 f"{pname}_locs_loop",
                pressure =            self.bg_pulse_pressure
            )
            treat_cmd.beginDataAcq(
                duration =            self.dose_monitoring_tonly_signal_duration,
                sampling_freq =       self.dose_monitoring_sampling_freq,
                gain =                self.dose_monitoring_background_gain,
                match_firing_phase =  2,
                start_wrt_nuc =       20e-6,
            )
            treat_cmd.set_prf( self.treatmentPRF*2 )
        with pcmd.beginSyncCmd(name=f"{pname}_timing_only_fg") as treat_cmd:
            if self.ac_delays is not None:
                treat_cmd.setAberrationCorrectionDelays(self.ac_delays)
            treat_cmd.fireAt( 
                loc =                 f"{pname}_locs_loop", 
                pressure =            20# TODO JOSEPH remove self.treatment_pressure
            )
            treat_cmd.beginDataAcq(
                duration =            self.dose_monitoring_tonly_signal_duration,
                sampling_freq =       self.dose_monitoring_sampling_freq,
                gain =                self.dose_monitoring_foreground_gain,
                match_firing_phase =  2,
                start_wrt_nuc =       20e-6,
                fpga_ops =            1,
                ch_data_ops =         [8,],
                board_data_ops =      [2,]
            )
            treat_cmd.set_prf( self.treatmentPRF*2 )

    def treatmentCmd_registrationLesions(self,pname=None):
        with self.t.startLoop( name = f"{pname}_reg_lesion_ppl_loop" , endVal = 30) as ppl_loop:
            with ppl_loop.startLoop( name=f"{pname}_reg_lesion_locs_loop", startVal=self.treatment_numSteeringLocs, endVal=self.treatment_numSteeringLocs+self.treatment_numRegLocs) as reg_loop:
                self.detectRespiratoryMotion(
                    parent_cmd =            reg_loop,
                    parent_name =           f"{pname}_reg_lesion_locs_loop"
                )
            with reg_loop.beginSyncCmd(name=f"{pname}_reg_no_acq_cmd") as reg_cmd:
                if self.ac_delays is not None:
                    reg_cmd.setAberrationCorrectionDelays(self.ac_delays)
                reg_cmd.fireAt(
                    loc =                 f"{pname}_reg_lesion_locs_loop",
                    pressure =            self.treatment_pressure
                )
                reg_cmd.set_prf( self.treatmentPRF )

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
                                            ct=self.ct_resp_gating, elements=self.bg_pulse_element_list[m])
                        resp_cmd.at_usec(self.tAcq_resp_gating)
                        resp_cmd.beginDataAcq(
                        duration =        self.resp_gating_signal_duration,
                        sampling_freq =   self.resp_gating_sampling_freq,
                        gain =            self.bg_pulse_adc_gain,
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
                        gain =                        self.bg_pulse_adc_gain,
                        transfer_data =               "now",
                        host_data_ops =   self.hostDataProcFuncs["identifyRefWf"],
                    )
                    etrig_cmd.set_prf(self.respCycleCheckinFreq_hz)

        self.t.executeCommand(f"{loop_name}_master")
        fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
        if saveName:
            print(f'\t saving to {self.treatmentDir+saveName}')
            os.rename(fnames[0],self.treatmentDir+saveName)
        else:
            print('trying to remove')
            # os.remove(fnames[0])
        self.resp_gating_cmd0_finished = True

    def detectRespiratoryMotion(self,parent_cmd,parent_name=''):
        resp_detect_cond = self.t.condNotModulo(parent_name,25)
        cond2 = self.t.condUserFlagIsSet(flag_num=1,init_flag_on_loop_entry=1)
        resp_conds = self.t.condAnd([resp_detect_cond,cond2])
        loop_name="active_resp_detect"
        with parent_cmd.beginWhileLoop(name=f"{loop_name}_loop"+parent_name,conds=resp_conds,maxIters=5000) as resp_detect_loop:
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
                    gain =                        self.bg_pulse_adc_gain,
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

    def doRespGatedTreatment_BGSub_All(self):
        loop_name="treatment"  
        if not(self.steering_locs_uploaded):
            self.t.uploadSteeringLocs(self.all_locs)
        
        print('inserting and getting')
        self._insertGetAndGenerateReferenceWaveformsCommands(saveName="test.npz")
        print('done getting')
        self.t.setupDataProcMemRegion(
            mem_idx =               0,
            bytes_per_ch_per_acq =  8,
            num_acqs =              self.treatment_numSteeringLocs
        )
        
        print("entering locs_loop")
        with self.t.startLoop(name=f"{loop_name}_locs_loop", endVal=self.treatment_numSteeringLocs) as locs_loop:
            self.detectRespiratoryMotion(
                parent_cmd =              locs_loop,
                parent_name =             f"{loop_name}_locs_loop"
            )
        
            #pre_treat_cond = self.t.condUserFlagIsSet(flag_num=2)
            #with locs_loop.beginIf( name = f"{loop_name}_pre_treatment_gain", conds = pre_treat_cond ) as pre_treat_cmd:
            #  self.treatmentCmd_preTreatCmd( pcmd = pre_treat_cmd , pname = loop_name )
            #
            #with locs_loop.beginElse( name = f"{loop_name}_treatment_cmds" ) as treat_block:
            acq_subcond1 = self.t.condNotModulo( f"{loop_name}_locs_loop" , self.dose_monitoring_acq_full_wf_every_nth_loc )
            acq_subcond2 = self.t.condEquals( f"{loop_name}_locs_loop" , (len(self.treat_locs)-1) )
            acq_cond = self.t.condOr([acq_subcond1,acq_subcond2])
            with locs_loop.beginIf( name = f"{loop_name}_dataAcqCond" , conds = acq_cond ) as data_acq_cmd:
                self.treatmentCmd_fullDataAcq( pcmd = data_acq_cmd , pname = loop_name )
                
            with locs_loop.beginElse( name = f"{loop_name}_acq_timing_only" ) as acq_timing_cmd:
                self.treatmentCmd_timeOnlyDataAcq( pcmd = acq_timing_cmd , pname = loop_name )
        
        print('doing reg lesion')
        self.treatmentCmd_registrationLesions( pname = loop_name )
        print('done reg lesion')
        
        ### pre-treatment, fire some test pulses to acquire data and optimize the gain settings for the treatment pulses
        #self.t.setUserFlag(flag_num=2)
        #self.t.executeCommand(f"{loop_name}_locs_loop")
        #self.updateTreatmentGainVals( pname = loop_name )
        #self.t.unsetUserFlag(flag_num=2)
        
        fnames = glob.glob(f"{self.treatmentDir}resp_gated_treatment_data_pls*")
        print(f'Treatment directory:  {self.treatmentDir}')

        for plsidx,plsN in enumerate(range(len(fnames),self.treatment_PulsesPerLoc)):
            print(f"current pulse: {plsN}/{self.treatment_PulsesPerLoc}")
            if self.syncBrokeFlag.value:#plsidx and not(plsidx % 5):
                print('inserting and getting')
                self._insertGetAndGenerateReferenceWaveformsCommands( doUpload = False )
            print('executing command')
            self.t.executeCommand(f"{loop_name}_locs_loop")
            print('done executing')
            fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
            os.rename(fnames[0],self.treatmentDir+"resp_gated_treatment_data_pls"+str(plsN)+".npz")
            print('getting dataprocmem')
            memRegionData = self.t.getDataProcMemRegion(mem_idx=0,data_type=np.int16)
            print('done getting dataprocmem')
            np.save(self.treatmentDir+"resp_gated_time_only_data"+str(plsN)+".npy", memRegionData)
            
        self.t.executeCommand(f"{loop_name}_reg_lesion_ppl_loop")


    def __init__(self,t,treatmentDir,ppl,cav_pressure=0, treat_locs=None, reg_locs=None):
        self.t = t
        self.hostDataProcFuncs = t.hostDataProcFuncs

        self.treatmentDir = treatmentDir
        self.ac_delays = None
        if os.path.exists(self.treatmentDir+"ac_delays.npy"):
            print("loading ac")
            self.ac_delays = np.load(self.treatmentDir+"ac_delays.npy")

        ### remove resp gating background signal file from previous experiments from root directory
        fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
        if len(fnames)==1:
            for fname in fnames:
                os.remove(fname)
        elif len(fnames) > 1:
            print("RECEIVED DATA FROM PREVIOUS COMMANDS FOUND IN THE ROOT DIRECTORY")
            exit()

        self.treat_locs = treat_locs # np.load(treatmentDir+"treatment_steering_locations.npy")# Tx Locs; randomized-orde
        self.reg_locs = reg_locs # np.load(treatmentDir+"reg_locs.npy")
        self.all_locs = np.vstack((self.treat_locs,self.reg_locs))

        self.resp_gating_cmd0_finished = False
        self.steering_locs_uploaded = False
        self.ac_started = False
        self.pthresh_started = False

        self.ref_bg_gain = 12
        self.ref_fg_gain = 6
        #########################################################
        ### TREATMENT PARAMETERS
        #########################################################
        self.dose_monitoring_sampling_freq = 5e6
        self.dose_monitoring_signal_duration = 350e-6
        self.dose_monitoring_tonly_signal_duration = 250e-6
        self.dose_monitoring_background_gain = 12
        self.dose_monitoring_foreground_gain = 6
        self.dose_monitoring_tAcq0 = 140e-6
        self.dose_monitoring_acq_full_wf_every_nth_loc = 25
        self.dose_monitoring_pre_treatment_ref_gain = 0

        self.treatment_PulsesPerLoc = ppl
        self.treatment_numSteeringLocs = len(self.treat_locs)
        self.treatment_numRegLocs = len(self.reg_locs)
        self.treatmentPRF = 500 # 2ms
        self.cav_pressure = cav_pressure
        self.treatment_pressure = self.cav_pressure*1.1
        self.bg_pulse_pressure = 0.5*self.treatment_pressure

        #########################################################
        ### RESPIRATORY CYCLE INTERROGATION PULSE PARAMETERS
        #########################################################
        self.resp_gating_sampling_freq = 5e6
        self.resp_gating_signal_duration = 100e-6
        self.tAcq_resp_gating = 80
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

        self.bg_pulse_adc_gain = 6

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




if __name__ == "__main__":
    ppl = 500
    locNum = 1
    treatmentDir = f"./loc{locNum}/"
    if not(os.path.isdir(treatmentDir)):
        os.makedirs(treatmentDir)
    # don't bother steering for reg or treat locations
    treat_locs = np.zeros((1000, 3))
    reg_locs = np.zeros((1000, 3))

    cav_pressure = 20
    ps_voltage = 80


    syncBrokeFlag = multiprocessing.Value("i",0)
    t = arrayServer.Transducer(DATAProcFuncs(doPlot=1,treatmentDir=treatmentDir,syncBrokeFlag=syncBrokeFlag))
    t.connectToFpgas(boards=np.arange(34))

    

    mf = t.userClass

    t.ppl = ppl
    t.hostDataProcFuncs = mf.hostDataProcFuncs

    t.connectToPowerSupply()
    t.setPowerSupplyVoltage(ps_voltage)
    t.setPowerSupplyCurrent(9)
    t.enablePowerSupplyOutput()

    t.setActiveTransducers(np.arange(0,t.nEls,1).astype(int))
    t.setVarAttenRestLvl(1)
    t.setAdcReferenceVals(gain=0)

    treatFuncs = TREATMENTFuncs(t,treatmentDir,ppl,cav_pressure, treat_locs=treat_locs, reg_locs=reg_locs)
    treatFuncs.syncBrokeFlag = syncBrokeFlag
    treatFuncs.ps_voltage = ps_voltage

    treatFuncs.cav_pressure = 30
    treatFuncs.treatment_pressure = 30
    treatFuncs.bg_pulse_pressure = 10

    t.setClientPrintoutOpts(print_fmsgs_for_sock_type=0, fmsg_dtypes=0, always_print_interrupt_reg=True, boards=list(range(33)))
    treatFuncs.doRespGatedTreatment_BGSub_All()
