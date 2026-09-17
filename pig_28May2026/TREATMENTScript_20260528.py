
import datetime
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
from sklearn.cluster import KMeans

import pyqtgraph as pg


from histotripsy.server import arrayServer
from histotripsy.utils.dataProc import (
  WaveformPlotter, BasicPlotter, PAMPlotter)

from histotripsy.utils.steeringGenerators import HCP
from histotripsy.utils.enumDefs import *

import get_dose_from_spring_model as DoseModel

SCRIPT_DIR = os.path.dirname(__file__)


""" NOTES: dose = 50ppl, w coalescence
"""

class SecondaryWindow(QtWidgets.QWidget):
  def __init__(self, *args, **kwargs):
    super(SecondaryWindow, self).__init__(*args, **kwargs)
    self.win = pg.GraphicsLayoutWidget()
    self.win.resize(1600, 900)
    self.win.setWindowTitle('SecondaryWindow')
    self.win.scene().sigMouseClicked.connect(self.onClick)
    self.setupWindow()
      
  def onClick(self, event):
    self.tLoc = self.axes[0].vb.mapSceneToView(event.scenePos())
    self.scatter[2].setData([self.tLoc.x()],[self.tLoc.y()])
    cycleAmps = np.zeros(self.numRefPulses)
    for g in range(self.numRefPulses):
      cycleAmps[g] = np.sum((self.refRespWf-self.refRespDataWfs[g,:,:])**2)
    
    cycleAmps = np.delete(cycleAmps,self.refRespWfNum)
    midVal = np.mean(cycleAmps)
      
  def setupWindow(self):
    self.axes = np.ndarray((1,), dtype=pg.PlotItem)
    self.lines = np.ndarray((2,), dtype=pg.PlotCurveItem)
    self.scatter = np.ndarray((3,), dtype=pg.ScatterPlotItem)
    self.hlines = np.ndarray((6,), dtype=pg.InfiniteLine)

    self.axes[0] = self.win.addPlot(row=0, col=0, rowspan=1, colspan=1)

    self.lines[0] = pg.PlotCurveItem(
      pen=pg.mkPen(color='b'),
    )
    self.axes[0].addItem(self.lines[0], z=0)
    self.lines[1] = pg.PlotCurveItem(
      pen=pg.mkPen(color='r'),
    )
    self.axes[0].addItem(self.lines[1], z=0)
    
    self.scatter[0] = pg.ScatterPlotItem(
      size=10,
      pen=pg.mkPen(None),
      brush=pg.mkBrush('b'),
    )
    self.axes[0].addItem(self.scatter[0], z=1)
    self.scatter[1] = pg.ScatterPlotItem(
      size=10,
      pen=pg.mkPen(None),
      brush=pg.mkBrush('r'),
    )
    self.axes[0].addItem(self.scatter[1], z=1)
    self.scatter[2] = pg.ScatterPlotItem(
      size=10,
      pen=pg.mkPen(None),
      brush=pg.mkBrush('g'),
    )
    self.axes[0].addItem(self.scatter[2], z=1)
    
    self.hlines[0] = pg.InfiniteLine(
      angle=0,
      pen=pg.mkPen('w', width=5),
    )
    self.axes[0].addItem(self.hlines[0], z=2)
    
    self.hlines[1] = pg.InfiniteLine(
      angle=0,
      pen=pg.mkPen('c', width=5, style=QtCore.Qt.DashLine),
    )
    self.axes[0].addItem(self.hlines[1], z=2)
    
    self.hlines[2] = pg.InfiniteLine(
      angle=0,
      pen=pg.mkPen('c', width=5, style=QtCore.Qt.DashLine),
    )
    self.axes[0].addItem(self.hlines[2], z=2)

    self.hlines[3] = pg.InfiniteLine(
      angle=0,
      pen=pg.mkPen('w', width=5),
    )
    self.axes[0].addItem(self.hlines[3], z=2)
    
    self.hlines[4] = pg.InfiniteLine(
      angle=0,
      pen=pg.mkPen('m', width=5, style=QtCore.Qt.DashLine),
    )
    self.axes[0].addItem(self.hlines[4], z=2)
    
    self.hlines[5] = pg.InfiniteLine(
      angle=0,
      pen=pg.mkPen('m', width=5, style=QtCore.Qt.DashLine),
    )
    self.axes[0].addItem(self.hlines[5], z=2)
      

  def plotData(self, refWfs, motionDetectStdThreshold):
    self.refRespDataWfs = refWfs
    self.numRefPulses = self.refRespDataWfs.shape[0]

    wfsSumAmp = np.zeros(self.numRefPulses)
    tMax = np.zeros(self.numRefPulses)
    for plsN in range(self.numRefPulses):
      wfsSumAmp[plsN] = np.sum((self.refRespDataWfs - self.refRespDataWfs[plsN])**2)
    
    self.refRespWfNum = np.argmin(wfsSumAmp)
    self.refRespWf = np.copy(self.refRespDataWfs[self.refRespWfNum])
    # print(f"Ref wfs {self.refRespWf[:8, 0]}, {self.refRespWf[:8, 100]}")
    cycleAmps = np.zeros(self.numRefPulses)
    for g in range(self.numRefPulses):
      cycleAmps[g] = np.sum((self.refRespWf-self.refRespDataWfs[g])**2)
    
    cycleAmps = np.delete(cycleAmps,self.refRespWfNum)
    midVal = np.mean(cycleAmps)
    
    self.threshVals_mean = [np.mean(cycleAmps[cycleAmps<midVal]),np.mean(cycleAmps[cycleAmps>midVal])]
    self.threshRange = [np.std(cycleAmps[cycleAmps<midVal]),np.std(cycleAmps[cycleAmps>midVal])]
    self.threshVals = np.zeros((2,2))
    self.threshVals[0,0] = self.threshVals_mean[0]-self.threshRange[0]*motionDetectStdThreshold
    self.threshVals[0,1] = self.threshVals_mean[0]+self.threshRange[0]*motionDetectStdThreshold
    self.threshVals[1,0] = self.threshVals_mean[1]-self.threshRange[1]*motionDetectStdThreshold
    self.threshVals[1,1] = self.threshVals_mean[1]+self.threshRange[1]*motionDetectStdThreshold
    
    self.lines[0].setData(cycleAmps)
    
    self.hlines[0].setValue(self.threshVals_mean[0])
    self.hlines[1].setValue(self.threshVals[0,0])        
    self.hlines[2].setValue(self.threshVals[0,1])
    self.hlines[3].setValue(self.threshVals_mean[1])
    self.hlines[4].setValue(self.threshVals[1,0])        
    self.hlines[5].setValue(self.threshVals[1,1])


class DATAProcFuncs(BasicPlotter):
  def identifyRefWf(self):
    print("identifying ref wf")
    refRespDataWfs = np.load(self.cSavedFileName)["wfs"][:,self.dataProc.rcvIdx,:]
    numRefPulses = refRespDataWfs.shape[0]
    motion_detect_std_threshold = 1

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

    if 0:
      w = SecondaryWindow()
      w.win.show()

      self.motion_detect_std_threshold = 2
      loop = QtCore.QEventLoop()
      w.plotData(refRespDataWfs,motion_detect_std_threshold)
      w.win.closeEvent = lambda event: loop.quit()
      loop.exec()

      self.refRespWf = w.refRespWf
      self.threshVals = w.threshVals
      self.respMotionDetected = 1
      reclen = self.refRespWf.shape[-1]

      self.refRespWfNum = w.refRespWfNum
      self.dataProc.setLongtermRefWf(0,self.refRespWfNum,reclen)
      self.curIdx = 0
      self.tLast = np.ones(430)*2
      self.syncBrokeFlag.value = 0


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
    #print(wfsSumAmp,self.threshVals[1,0],wfsSumAmp/self.threshVals[1,0])
    self.respMotionDetected = 0 if ( wfsSumAmp < self.threshVals[1,0] ) else 1
    self.tLast[(self.curIdx % len(self.tLast))] = not(self.respMotionDetected)*2 # interrogation pulses are launched half as often when no motion is detected, this balances the counter variables
    self.curIdx += 1
    color = COLORS.FAIL if self.respMotionDetected else COLORS.OKGREEN
    self.sflag = np.round(100*np.sum(self.tLast)/len(self.tLast),2)
    print(f"resp_detect: {color}{17*('-' if self.respMotionDetected else '+')}{COLORS.ENDC}, sflag: {self.sflag}, cav_detected: {self.cavDetectedCount.value}/{self.cur_cav_detect_location} [{self.cav_detect_location_count}]",end="\r")
    if not(self.syncBrokeFlag.value):
      self.syncBrokeFlag.value = 1 if ((np.sum(self.tLast)/len(self.tLast)) < 0.05) else 0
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
      

  def detectCavitationFast(self):
    max_energy = np.zeros(264,dtype=np.float32)
    bin_idx = np.zeros(264,dtype=np.uint8)
    for bdn in range(33):
      cpr = self.dataProc.cliProcResults[bdn]
      max_energy[(bdn*8):(bdn+1)*8] = cpr.f[2:]
      bin_idx[(bdn*8):(bdn+1)*8] = cpr.u8[:8]
    self.cur_cav_detect_location = int(np.round(cpr.steering_loc.x))
    self.cav_detect_location_count = int(np.round(cpr.steering_loc.y))
    bin_idx = bin_idx[max_energy>0]
    max_energy = max_energy[max_energy>0]
    if np.mean(max_energy) > 2:
      mbi = np.mean(bin_idx)
      sb = len(np.argwhere(np.abs(mbi-bin_idx)<=2))
      if (sb/len(bin_idx)) > 0.67:
        self.cavDetectedCount.value += 1
    color = COLORS.FAIL if self.respMotionDetected else COLORS.OKGREEN
    print(f"{color}{17*('-' if self.respMotionDetected else '+')}{COLORS.ENDC}, sflag: {self.sflag}, cav_detected: {self.cavDetectedCount.value}/{self.cur_cav_detect_location} [{self.cav_detect_location_count}]",end="\r")


  def onDataProcRes(self):
    cpr = self.dataProc.cliProcResults[0].host_data_ops
    if cpr in [self.hostDataProcFuncs["detectRespMotionFast"]]:
      self.dataProcFuncGroups[cpr]()
      if self.dataProc.checkBreakUnsetLoopFlags() and not(self.respMotionDetected):
        self.dataProc.sendBreakUnsetReply()
    elif cpr in [self.hostDataProcFuncs["detectRespMotionFastTimeStamp"],
                  self.hostDataProcFuncs["detectRespMotionFastTimeStampCavPulse"],
                  self.hostDataProcFuncs["detectCavitationFast"]]:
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


  def __init__(self, doPlot=0, treatmentDir=None, syncBrokeFlag=None, cavDetectedCount=None, *args, **kwargs):
    BasicPlotter.__init__(self, *args, **kwargs)
    self.syncBrokeFlag = syncBrokeFlag
    self.cavDetectedCount = cavDetectedCount

    self.dataProcFuncGroups = (self.identifyRefWf,self.detectRespMotion,self.detectRespMotionFast,self.detectRespMotionFastTimeStamp,
                self.detectRespMotionFastTimeStampCavPulse,self.detectCavitationFast)
    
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
    self.cav_detected = 0
    self.cur_cav_detect_location = 0
    self.cav_detect_location_count = 1
    
    self.hostDataProcFuncs = { "identifyRefWf" : 0,
                "detectRespMotion": 1,
                "detectRespMotionFast": 2,
                "detectRespMotionFastTimeStamp" : 3,
                "detectRespMotionFastTimeStampCavPulse" : 4,
                "detectCavitationFast": 5,
                "no_ops" : 6}
    for key, value in kwargs.items():
      if "doPlot" in key:
        self.doPlot = value






class TREATMENTFuncs():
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

  def detectRespiratoryMotion(self,parent_cmd,parent_name=''):
    resp_detect_cond = self.t.condNotModulo(parent_name,25)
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



  def dylan_pingClusters(self):
    cmd_name = "dylan_ping_clusters"
    data = self.t.arrayCoords #np.load('coords.npy')

    points = np.zeros((t.nEls,2))
    points[:,0] = data[:,0]
    points[:,1] = data[:,1]

    kmeans = KMeans(n_clusters=15, random_state=0, n_init=10)
    kmeans.fit(points)

    # 3. Get cluster labels and centroids
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    K = kmeans.n_clusters

    list_of_indices = [np.argwhere(labels == i).flatten() for i in range(K)]

    cluster_indices_array = np.array(list_of_indices, dtype=object)

    for i in range(K):
        print(cluster_indices_array[i])

    # delays = np.load('freefield_delays.npy')
    N_ELS = K
    N_AVGS = 1 
    td = 37.5 - 10
    trig_dur = 10e-6
    LOC = np.array([ 0,-0 ,0 ])

    PRF = 50
    VOLTAGE = 40
    CHARGE_TIME = 3e-6 ##0.175e-6
    mask = np.ones(260).astype('bool')  #+ np.load('spot1_collapse_mask_65.npy')

    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)
    print("SETTING PS VOLTAGE")

    sets = np.zeros((10,10))

    self._insertGetAndGenerateReferenceWaveformsCommands()

    with t.startLoop(name="outer",endVal=60) as oloop:
      self.detectRespiratoryMotion(
        parent_cmd =              oloop,
        parent_name =             "outer"
      )
      for el in range(N_ELS):
          loopName = f"loop_{el}"
          with oloop.startLoop(name=loopName,startVal=0,endVal=N_AVGS) as iloop:
            #self.detectRespiratoryMotion(
            #  parent_cmd =          iloop,
            #  parent_name =         f"{loopName}")
            with iloop.beginSyncCmd(name=f"cmd_{el}") as cmd:
              cmd.at_sec(0)
              # cmd.setAberrationCorrectionDelays(ac_delays_usec=delays)
              cmd.fireAt(loc=LOC, ct=CHARGE_TIME, elements=cluster_indices_array[el])
              cmd.at_usec(td)
              cmd.setTrig(trig_num=0,duration=trig_dur)
              cmd.at_sec(1/PRF)

    t.executeCommand("outer")

    
  def dylan_pingClusters_scany(self):
    cmd_name = "dylan_ping_clusters"
    data = self.t.arrayCoords #np.load('coords.npy')

    points = np.zeros((t.nEls,2))
    points[:,0] = data[:,0]
    points[:,1] = data[:,1]

    kmeans = KMeans(n_clusters=15, random_state=0, n_init=10)
    kmeans.fit(points)

    # 3. Get cluster labels and centroids
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    K = kmeans.n_clusters

    list_of_indices = [np.argwhere(labels == i).flatten() for i in range(K)]

    cluster_indices_array = np.array(list_of_indices, dtype=object)

    for i in range(K):
        print(cluster_indices_array[i])

    # delays = np.load('freefield_delays.npy')
    N_ELS = K
    N_AVGS = 1 
    td = 37.5 - 10
    trig_dur = 10e-6

    PRF = 200
    VOLTAGE = 40
    CHARGE_TIME = 3e-6 ##0.175e-6
    mask = np.ones(260).astype('bool')  #+ np.load('spot1_collapse_mask_65.npy')

    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)
    print("SETTING PS VOLTAGE")

    sets = np.zeros((10,10))
    scan_Y = np.linspace(-10,10,20)
    LOC = np.zeros([len(scan_Y),3])
    LOC[:,1] = scan_Y


    # self._insertGetAndGenerateReferenceWaveformsCommands()

    with t.startLoop(name="outer",endVal=1) as oloop:
      # self.detectRespiratoryMotion(
      #  parent_cmd =          oloop,
      #  parent_name =         "outer")
      
      for scn in range(len(scan_Y)):
        print(LOC[scn,:])
        for el in range(N_ELS):
            loopName = f"{scn}_loop_{el}"
            with oloop.startLoop(name=loopName,startVal=0,endVal=N_AVGS) as iloop:
              with iloop.beginSyncCmd(name=f"{scn}_cmd_{el}") as cmd:
                cmd.at_sec(0)
                # cmd.setAberrationCorrectionDelays(ac_delays_usec=delays)
                cmd.fireAt(loc=LOC[scn,:], ct=CHARGE_TIME, elements=cluster_indices_array[el])
                cmd.at_usec(td)
                cmd.setTrig(trig_num=0,duration=trig_dur)
                cmd.at_sec(1/PRF)

    t.executeCommand("outer")


  def dylan_cavi(self):
    
    VOLTAGE = 80
    CHARGE_TIME = 3e-6
    SAMP = 12.5e6
    RCV_START = 140
    DURATION = 300e-6
    PRF = 50
    GAIN = 0
    nPulses = 15
    trigDelay = 27.5

    y_steer = 0
    LOC = [0,y_steer,0]

    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)

    # do resp gating
    self._insertGetAndGenerateReferenceWaveformsCommands()

    with self.t.startLoop(name="dylan_outer",endVal=1) as oloop:
      self.detectRespiratoryMotion(
       parent_cmd =          oloop,
       parent_name =         "dylan_outer")
      
      with oloop.startLoop(name="dylan_inner",endVal = nPulses) as iloop:
        with iloop.beginSyncCmd(name="dylan_sync") as cmd:
          cmd.at_usec(0)

          cmd.fireAt(loc=LOC, units='mm', ct = CHARGE_TIME)
          cmd.at_usec(trigDelay)
          cmd.setTrig(trig_num=0, duration = 10e-6)

          cmd.at_usec(RCV_START)
          cmd.beginDataAcq(
            duration = DURATION,
            sampling_freq  = SAMP,
            transfer_data = "after_loop",
            gain = GAIN )

          cmd.at_sec(1/PRF)
    self.t.executeCommand("dylan_outer")

  def dylan_pingClusterRec(self):

    data = self.t.arrayCoords #np.load('coords.npy')

    points = np.zeros((t.nEls,2))
    points[:,0] = data[:,0]
    points[:,1] = data[:,1]

    kmeans = KMeans(n_clusters=15, random_state=0, n_init=10)
    kmeans.fit(points)

    # 3. Get cluster labels and centroids
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    K = kmeans.n_clusters

    list_of_indices = [np.argwhere(labels == i).flatten() for i in range(K)]

    cluster_indices_array = np.array(list_of_indices, dtype=object)

    for i in range(K):
        print(cluster_indices_array[i])

    # delays = np.load('freefield_delays.npy')
    
    N_ELS = K
    N_AVGS = 1 
    td = 37.5 - 10
    trig_dur = 10e-6

    VOLTAGE = 40
    CHARGE_TIME = 3e-6
    SAMP = 12.5e6
    RCV_START = 140
    DURATION = 300e-6
    PRF = 10
    GAIN = 0
    nCycles = 60

    y_steer = 0
    LOC = [0,y_steer,0]

    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)

    self._insertGetAndGenerateReferenceWaveformsCommands()

    with self.t.startLoop(name = "outer", endVal = nCycles) as oloop:

      self.detectRespiratoryMotion(
        parent_cmd =          oloop,
        parent_name =         "outer"
      )

      for el in range(N_ELS):
        with oloop.beginSyncCmd(name = "cluster") as cmd:

          cmd.at_usec(0)
          cmd.beginDataAcq(
            duration = DURATION,
            sampling_freq = SAMP,
            transfer_data = "after_loop",
            gain = GAIN
          )
          cmd.fireAt(
            loc=LOC,
            ct=CHARGE_TIME,
            elements=cluster_indices_array[el]
          )
          cmd.at_usec(td)
          cmd.setTrig(trig_num=0, duration=trig_dur)
          cmd.at_sec(1/PRF)

    self.t.executeCommand("outer")


  def ellen_setGain(self):
    START_T = 230 # WINDOW START TIME IN MICROSECONDS
    END_T = 500 # WINDOW END TIME IN MICROSECONDS

    N_PULSES = 20 # NUMBER OF PULSES USED TO ESTIMATE GAIN
    PRF = 1000

    CHARGE_TIME_HIGH = 3 # (us)
    CHARGE_TIME_LOW = 2 # (us)

    VAR_ATTN_ON = 1

    SAMPLE_FREQ = 12.5e6

    VOLTAGE = 80
    # gain stuff

    DC_GAIN_MARGIN = .8


    # save settings
    FILEPATH = "/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/setGain/" 
    FILENAME = "spot2" # FILE NAME, WILL BE APPENDED WITH DATE, TIME AND FILETYPE

    print('Data will be saved with header "' + FILENAME + '"')

    ########################################################################

    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")
    gain_filename = FILEPATH + FILENAME + '_gaindata_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'

    self.t.setVarAttenRestLvl(VAR_ATTN_ON) #TURN ON VARIABLE ATTENUATOR

    self.t.enablePowerSupplyOutput()
    self.t.setPowerSupplyCurrent(5)
    self.t.setPowerSupplyVoltage(VOLTAGE)
    duration = (END_T - START_T)
    charge_times = np.array([CHARGE_TIME_HIGH, CHARGE_TIME_LOW])

    self._insertGetAndGenerateReferenceWaveformsCommands()
    # RECEIVE PULSES AT ALTERNATING CHARGE TIME
    with self.t.startLoop(name='outerLoop',endVal=1) as outerLoop:
      with outerLoop.startLoop(name='setGain',endVal=20) as gainLoop:
        with gainLoop.startLoop(name='mod2', endVal=2) as modLoop:
          self.detectRespiratoryMotion(
            parent_cmd =          gainLoop,
            parent_name =         f"mod2")
          with modLoop.beginIf(name="ifCond",conds=t.condNotModulo('mod2',2)) as cond0:
            with cond0.beginSyncCmd(name="nmod") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[0])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: setGain',
                  gain=-5) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)
          with modLoop.beginElse(name="elseCond") as cond1:
            with cond1.beginSyncCmd(name="nmod") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[1])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: setGain',
                  gain=-5) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)

    self.t.executeCommand('outerLoop')


    fnames = glob.glob(f"/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/outdata*")
    if len(fnames) > 1:
      print("SO MANY FNAMES")
    for fname in fnames:
      print(fname)
      os.rename(fname,FILEPATH + "current_gaindata.npz")

    # LOOK FOR THE MAXIMUM RECEIVE VALUE FROM THE HIGH CT PULSES
    gaindata = np.load(FILEPATH + "current_gaindata.npz")["wfs"]
    gaindata = gaindata - np.mean(gaindata,axis=2)[:,:,np.newaxis]
    np.save(FILEPATH + FILENAME, gaindata)


    max_vals = np.max(gaindata,axis=2)
    min_vals = np.min(gaindata,axis=2)
    meanPP = np.mean(max_vals - min_vals,axis=0) + np.std(max_vals - min_vals, axis=0)
    mx = np.max(meanPP)

    print('Max average peak to peak: ', mx)

    if(mx >= 4096.0):
      print('Signal is clipping at the lowest gain level.')

    gain =  4096.0 / mx * DC_GAIN_MARGIN
    print(gain)

    # CONVERT TO DECIBEL INCREASE
    dc_gain_db = max(20 * np.log10(gain) - 5, -5)

    print('Gain set to: ', dc_gain_db)
    np.save(gain_filename,dc_gain_db)
    np.save(FILEPATH + "current_gain.npy",dc_gain_db)

    return gaindata


  def ellen_rcvCol(self,gainVal=0):
    START_T = 230 # COLLAPSE WINDOW START TIME IN MICROSECONDS
    END_T =  500 # COLLAPSE WINDOW END TIME IN MICROSECONDS
    N_PULSES = 20 # NUMBER OF PULSES FOR RECEIVING ACE SIGNALS
    PRF = 1000

    CHARGE_TIME_HIGH = 3 # (us)
    CHARGE_TIME_LOW = 2 # (us)

    VAR_ATTN_ON = 1

    SAMPLE_FREQ = 12.5e6

    VOLTAGE = 80

    DO_USE_CURRENT_GAIN_VAL = 1 # LOAD GAIN VAL FROM FILE 'current_gain.npy'

    # plotting
    DO_PLOT_ACE_DATA = False

    # save settings
    FILEPATH = "/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/rcvCol/"
    FILENAME = 'spot2' # FILE NAME, WILL BE APPENDED WITH DATE, TIME AND FILETYPE

    print('Data will be saved with header "' + FILENAME + '"')

    ########################################################################


    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")
    ace_filename = FILEPATH + FILENAME + '_acedata_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'
    ace_meta_filename = FILEPATH + FILENAME + '_acemetadata_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'


    self.t.setPowerSupplyVoltage(VOLTAGE)

    duration = (END_T - START_T)
    charge_times = np.array([CHARGE_TIME_HIGH, CHARGE_TIME_LOW])
        
    if(DO_USE_CURRENT_GAIN_VAL):
      gain = np.round(np.load("/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/setGain/current_gain.npy"),2)
      
    else: 
      gain = gainVal

    print(gain)

    self._insertGetAndGenerateReferenceWaveformsCommands()
    # RECEIVE PULSES AT ALTERNATING CHARGE TIME
    with self.t.startLoop(name='outerLoop1',endVal=1) as outerLoop:
      with outerLoop.startLoop(name='rcvCol',endVal=20) as gainLoop:
        with gainLoop.startLoop(name='mod2_2', endVal=2) as modLoop:
          self.detectRespiratoryMotion(
            parent_cmd =          gainLoop,
            parent_name =         f"mod2_2")
          with modLoop.beginIf(name="ifCond",conds=t.condNotModulo('mod2_2',2)) as cond0:
            with cond0.beginSyncCmd(name="nmod") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[0])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: rcvCol',
                  gain=gain) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)
          with modLoop.beginElse(name="elseCond") as cond1:
            with cond1.beginSyncCmd(name="nmod") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[1])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: rcvCol',
                  gain=gain) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)

    self.t.executeCommand('outerLoop1')
    fnames = glob.glob("/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/outdata*")
    for fname in fnames:
    
      os.rename(dst="/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/rcvCol/outdata.npz", src=fname)

    ace = np.load("/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/rcvCol/outdata.npz")["wfs"]
    ace = ace - np.mean(ace,axis=2)[:,:,np.newaxis] # subtract DC offset
    np.save("/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/rcvCol/current_ace_file_collapse.npy",ace)
    np.save(ace_filename,ace)

    savedict = {"START_T": START_T, "END_T": END_T, "N_PULSES": N_PULSES, "PRF": PRF, "VOLTAGE": VOLTAGE, "CHARGE_TIME": charge_times, "SAMPLE_FREQ": SAMPLE_FREQ, "GAIN": gain}
    np.save(ace_meta_filename, savedict)


    if (np.max(ace) > 2047) or (np.min(ace) < -2047):
     print('Data are clipping on channels: ',np.unique(np.transpose(np.logical_or(ace < -2047, ace > 2047).nonzero())[:,1]))
     print('Data are clipping on pulses: ', np.unique(np.transpose(np.logical_or(ace < -2047, ace > 2047).nonzero())[:,0]))


    ace = np.abs(ace)
    ace = 20 * np.log10(ace, where=ace>0)
    return ace

  
  def ellen_measThresh(self):
    # SET THINGS HERE
    ########################################################################

    # set true to use the most recent correction, saved in 'current_correction_file.npy'
    DO_USE_CURRENT_FILE = 0

    # if above is set to false, then load correction file specified by:
    CORRECTION_FILENAME = "/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/rcvCol/current_correction.npy"

    # plot settings
    DO_PLOT_LOGSCALE = 1 # BOOLEAN FOR PLOT LOG SCALE
    DO_PLOT_2PULSE_SUBTRACTION = 0 # BOOLEAN FOR PLOT SUBTRACTED DATA 

    # data acq. settings

    SAMPLE_FREQ = 12.5e6

    # TURN VARIABLE ATTENUATOR ON/OFF HERE:
    DO_TURN_ON_ATTEN = 1 # BOOLEAN FOR VARIABLE ATTENUATOR

    # ARRAY POWER
    CHARGE_TIME = 3 # (us)

    # SET TIME WINDOW FOR CAVITATION HERE:
    START_T = 50 # WINDOW START TIME IN MICROSECONDS
    END_T = 500 # WINDOW END TIME IN MICROSECONDS

    # SET NUMBER OF PULSES TO COLLECT HERE:
    N_PULSES = 25

    # SET PRF HERE:
    PRF = 50 # (Hz)

    # SET OUTPUT FILEHEADER HERE:
    FILEPATH = "/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/measThresh/"
    FILENAME = 'spot2' # will be appended with date, time, and estimated focal pressure

    # SET VOLTAGES HERE: 
    VOLTAGES = np.arange(10,85,10,dtype=int)
    GAINS = ((np.linspace(9,-5,len(VOLTAGES))*8).astype(int)/8).astype(np.float32)

    # STEERING
    IS_EFS = 0
    LOCATION_X = 0
    LOCATION_Y = 10
    LOCATION_Z = 0

    ########################################################################
    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")
    np.save(FILEPATH + FILENAME + '_gains' +  str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy', GAINS)


    duration = (END_T - START_T)

    delays = np.load(CORRECTION_FILENAME) #np.load('./ellen_other/current_correction.npy')

    duration = (END_T - START_T)*1e-6
    # plt.plot(delays)

    self.t.setVarAttenRestLvl(DO_TURN_ON_ATTEN) #TURN ON VARIABLE ATTENUATOR


    self._insertGetAndGenerateReferenceWaveformsCommands()
    for voltage in range(len(VOLTAGES)):
      self.t.setPowerSupplyVoltage(VOLTAGES[voltage])
      for ac_cond in ["with","no"]:
        currentDateAndTime = datetime.datetime.now()
        currentTime = currentDateAndTime.strftime("%H:%M:%S")
        if(IS_EFS):
          filename = FILEPATH + FILENAME + f'_threshdata_{ac_cond}AC_' + 'efs_' + 'locX' + str(LOCATION_X) + '_locY' + str(LOCATION_Y) + '_locZ' + str(LOCATION_Z) + '_' + str(VOLTAGES[voltage]) + 'V_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'
        else:
          filename = FILEPATH + FILENAME + f'_threshdata_{ac_cond}AC_' + 'mfs_' + 'locX' + str(LOCATION_X) + '_locY' + str(LOCATION_Y) + '_locZ' + str(LOCATION_Z) + '_' + str(VOLTAGES[voltage]) + 'V_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npz'

        # self._insertGetAndGenerateReferenceWaveformsCommands(doUpload=False)
        with self.t.startLoop(name=f"{ac_cond}AC{VOLTAGES[voltage]}", endVal=N_PULSES) as ac_loop:
          self.detectRespiratoryMotion(
            parent_cmd =          ac_loop,
            parent_name =         f"{ac_cond}AC{VOLTAGES[voltage]}")
          with ac_loop.beginSyncCmd() as cmd:
            if ac_cond == "with":
              cmd.setAberrationCorrectionDelays(ac_delays_usec=delays)
            if(IS_EFS):
              cmd.fireAt(loc=(LOCATION_X,LOCATION_Y,LOCATION_Z), units='mm',ct_usec=CHARGE_TIME)
            else:
              cmd.fireAt(loc=(0,0,0), units='mm',ct_usec=CHARGE_TIME)
            cmd.at_usec(START_T)
            cmd.beginDataAcq(duration=duration,
                          sampling_freq=SAMPLE_FREQ,
                          match_firing_phase=0,
                          transfer_data="after_loop",
                          store_data_on_fpga=0,gain = GAINS[voltage])
            cmd.at_sec(1/PRF)

        self.t.executeCommand(f"{ac_cond}AC{VOLTAGES[voltage]}")
        fnames = glob.glob("/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/outdata*")
        for fname in fnames:
          os.rename(fname,filename)

  def ellen_resp_cycle(self):
    # SET THINGS HERE:

    PRF = 200 # Hz
    DURATION = 20 # s
    START_T = 220 # us
    END_T = 500 # us

    SAMPLE_FREQ = 12.5e6 # Hz
    DO_TURN_ON_ATTEN = 1 
    GAIN = 0 # dB

    VOLTAGE = 80 # V
    CHARGE_TIME = 3 # us

    FILENAME = "/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/resp_cycle/spot1"

    ##########################################################################
    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")

    npulses = int(PRF * DURATION)
    duration = (END_T - START_T)

    self.t = arrayServer.Transducer()
    self.t.connectToFpgas()
    self.t.connectToPowerSupply()
    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)
    self.t.enablePowerSupplyOutput()

    self.t.setActiveTransducers(np.arange(0,260,1).astype(int))
    self.t.setVarAttenRestLvl(DO_TURN_ON_ATTEN) #TURN ON VARIABLE ATTENUATOR

    with self.t.startLoop(name='pls', endVal=npulses) as pls:
      with pls.beginSyncCmd() as cmd:
        cmd.at_usec(0)
        cmd.fireAt(loc=(0,0,0),ct_usec=CHARGE_TIME)
        cmd.at_usec(START_T)
        cmd.beginDataAcq(duration_usec=duration,
                      sampling_freq=SAMPLE_FREQ,
                      match_firing_phase=0,
                      transfer_data="after_loop",
                      store_data_on_fpga=0, gain=GAIN)
        cmd.at_sec(1/PRF)
      

    fnames = glob(f"outdata*")
    if len(fnames) > 1:
      print("SO MANY FNAMES")
    for fname in fnames:
      os.rename(fname, FILENAME + '_' + fname[:-4] + '_resp_' +  str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npz')

  def ellen_pulse_echo(self):

    # SET THINGS HERE:
    VOLTAGE = 25 # V
    CHARGE_TIME = 3e-6 # s
    PRF = 1000 # Hz


    SAMPLE_FREQ = 12.5e6 # Hz

    START_T = 0 # us
    END_T = 300 # us

    VAR_ATTN_ON = False

    N_AVGS = 1

    GAIN = -5 # dB

    FILENAME = "/Users/joel/Documents/Documents - Joseph's MacBook Pro/Files/VS Code/treatment_script/pig_28May2026/ellen/pulse_echo/test_varAttnOff"


    #########################
    duration = (END_T - START_T)

    self.t = arrayServer.Transducer()
    self.t.connectToFpgas(np.arange(33))
    nEls = self.t.nEls

    self.t.connectToPowerSupply()
    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)
    self.t.enablePowerSupplyOutput()

    self.t.setVarAttenRestLvl(VAR_ATTN_ON)
    self.t.setActiveTransducers(np.arange(0,nEls,1).astype(int))


    self.t.setAdcReferenceVals(
      gain = GAIN,
      unsigned_int=0
    )

    # ~ with self.t.startLoop(name='outer',endVal = 1) as outer:
    # ~ with self.t.startLoop(name='inner',endVal=N_AVGS) as inner:
      # ~ with inner.beginSyncCmd(name='fire1_rcvAll') as cmd:
        # ~ cmd.at_usec(0)
        # ~ cmd.fireAt(loc=(0,0,0),ct=CHARGE_TIME, elements=[0])
        # ~ cmd.at_usec(START_T)
        # ~ cmd.beginDataAcq(
          # ~ duration_usec=duration,
          # ~ sampling_freq=SAMPLE_FREQ,
          # ~ transfer_data='after_loop')
        # ~ cmd.at_sec(1/PRF)
        
    # ~ for elN in range(nEls):
      # ~ print('element ', str(elN))
      # ~ with self.t.modifySyncCmd('fire1_rcvAll') as modCmd:
        # ~ modCmd.fireAt(loc=(0,0,0), ct=0e-6, elements=np.arange(nEls), ignore_ct_warning=True)
        # ~ modCmd.fireAt(loc=(0,0,0), ct=CHARGE_TIME, elements=[elN])
      
      # ~ self.t.executeCommand('inner')

    self._insertGetAndGenerateReferenceWaveformsCommands()
    with self.t.startLoop(name='outer', endVal=1) as outer:
      self.detectRespiratoryMotion(
        parent_cmd =          outer,
        parent_name =         "outer"
      )
      with outer.startLoop(name='inner', endVal=N_AVGS) as inner:
        for el in range(nEls):
          with inner.beginSyncCmd() as cmd:
            cmd.fireAt(loc=(0,0,0),ct=CHARGE_TIME,elements=[el])
            cmd.at_usec(START_T)
            cmd.beginDataAcq(
              duration_usec=duration,
              sampling_freq=SAMPLE_FREQ,
              transfer_data='after_loop')
            cmd.at_sec(1/PRF)

    print('hiii!')
    t.executeCommand('outer',terminate_on_completion=0)
      
    print('the program has ended')

    t2 = time.time()
    time.sleep(.1)

    wfs = np.load("outdata0.npz")["wfs"]
    wfs = wfs - np.mean(wfs,axis=2)[:,:,np.newaxis] # subtract DC offset
    print(wfs.shape)


    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")
    surfdata_filename = FILENAME + '_surfdata_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'
    surf_metadata_filename = FILENAME + '_surfmetadata_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'


    np.save(surfdata_filename,wfs)

    savedict = {"START_T": START_T, "END_T": END_T, "N_AVGS": N_AVGS, "PRF": PRF, "VOLTAGE": VOLTAGE, "CHARGE_TIME": CHARGE_TIME, "SAMPLE_FREQ": SAMPLE_FREQ, "GAIN": GAIN, "VAR_ATTEN_ON": VAR_ATTN_ON}
    np.save(surf_metadata_filename, savedict)


    TIME_INDEX_CUTOFF = 500

    if (np.max(wfs[:,:,TIME_INDEX_CUTOFF:]) > 2047) or (np.min(wfs[:,:,TIME_INDEX_CUTOFF:]) < -2047):
      print('Data are clipping on channels: ',np.unique(np.transpose(np.logical_or(wfs[:,:,TIME_INDEX_CUTOFF:]< -2047, wfs[:,:,TIME_INDEX_CUTOFF:]> 2047).nonzero())[:,1]))
      print('Data are clipping on pulses: ', np.unique(np.transpose(np.logical_or(wfs[:,:,TIME_INDEX_CUTOFF:] < -2047, wfs[:,:,TIME_INDEX_CUTOFF:] > 2047).nonzero())[:,0]))


    return wfs

    # ~ ace = np.abs(ace)
    # ~ ace = 20 * np.log10(ace, where=ace>0)

  def __init__(self,t,treatmentDir,cav_pressure=0):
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
    self.resp_gating_signal_duration = 100e-6
    self.tAcq_resp_gating = 50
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



if __name__ == "__main__":

  locNum = 1
  steering_width = 11
  treatmentDir = f"./loc{locNum}/"
  if not(os.path.isdir(treatmentDir)):
    os.makedirs(treatmentDir)

  cav_pressure = 50
  ps_voltage = 70

  syncBrokeFlag = multiprocessing.Value("i",0)
  cavDetectedCount = multiprocessing.Value("i",0)
  t = arrayServer.Transducer(DATAProcFuncs(doPlot=1,treatmentDir=treatmentDir,syncBrokeFlag=syncBrokeFlag,cavDetectedCount=cavDetectedCount))


  t.connectToFpgas(boards=np.arange(34))

  mf = t.userClass

  t.hostDataProcFuncs = mf.hostDataProcFuncs

  t.connectToPowerSupply()
  t.setPowerSupplyVoltage(ps_voltage)
  t.setPowerSupplyCurrent(9)
  t.enablePowerSupplyOutput()

  t.setActiveTransducers(np.arange(0,t.nEls,1).astype(int))
  t.setVarAttenRestLvl(1)
  t.setAdcReferenceVals(gain=0)
  

  treatFuncs = TREATMENTFuncs(t,treatmentDir,cav_pressure)
  treatFuncs.syncBrokeFlag = syncBrokeFlag
  treatFuncs.cavDetectedCount = cavDetectedCount
  treatFuncs.ps_voltage = ps_voltage

  # === These can happen whenever ===
  
  # === Ellen Funcs ===

  # gaindata = treatFuncs.ellen_setGain()
  # if 1:
  #   START_T = 310
  #   END_T = 380
  #   gaindata = np.abs(gaindata)
  #   gaindata = 20 * np.log10(gaindata)
  #   plt.figure(figsize=(12,9))
  #   for i in reversed(range(gaindata.shape[0])):
  #     plt.imshow(gaindata[i,:,:],aspect='auto',extent=(START_T, END_T, 260,0),interpolation='none',vmin=0,vmax=60)
  #     plt.title(str(i) + ' pulse, max: ' + str(np.max(np.abs(gaindata[i,:,:]))))
  #     plt.colorbar()
  #     plt.show()
  # ace = treatFuncs.ellen_rcvCol()
  # if (1):
  #    for i in reversed(range(ace.shape[0])):
  #      plt.figure(figsize=(12,9))
  #      plt.imshow(ace[i,:,:],aspect='auto',interpolation='none',vmin=0,vmax=60,)
  #      plt.title('raw ACE data, max: ' + str(np.max(np.abs(ace[i,:,:]))))
  #      plt.colorbar()
  #      plt.show()
  treatFuncs.ellen_measThresh()
  # treatFuncs.ellen_resp_cycle()
  # wfs = treatFuncs.ellen_pulse_echo()
  # if (1):
  #   TIME_INDEX_CUTOFF = 500
  #   for i in reversed(range(wfs.shape[0])):
  #     plt.figure(figsize=(12,9))
  #     plt.imshow(wfs[i,:,TIME_INDEX_CUTOFF:],aspect='auto',interpolation='none')#,vmin=0,vmax=60,)
  #     plt.title('raw waveforms, max: ' + str(np.max(np.abs(wfs[:,:,TIME_INDEX_CUTOFF:]))))
  #     plt.colorbar()
#     plt.show()




  # === Dylan Funcs ===

  # treatFuncs.dylan_pingClusters()
  # treatFuncs.dylan_pingClusters_scany()
  # treatFuncs.dylan_cavi()
  # treatFuncs.dylan_pingClusterRec()




  print('finished ping scan func')
  exit()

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

  # exit()
  # check for 'x' in the pstring value
  #pval1 = 85.0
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

  # === dose monitoring data ===

  if 1:
    #treatFuncs.doAutoGain()
    #treatFuncs.getPreTreatment27PtDoseCheckData_RespGated_PerPtTransfer(is_ref_wf=True)
    treatFuncs.getPreTreatment27PtDoseCheckData_RespGated_PerPtTransfer(is_ref_wf=False)

  # === using the dose data, prescribe a dose ===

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

  # === "go" ===

  treatFuncs.acquireCavDetectRef_All()
  treatFuncs.doRespGatedTreatment_All()#realPPL)

  #treatFuncs.respDetectionVideo()


  














