"""Host side of respiratory gating and cavitation monitoring for TREATMENTScript_20261117.

DATAProcFuncs is the plotter class handed to the Transducer. Its callbacks run on the
host for every pulse the boards send back: identifyRefWf picks the reference waveform
and the gate thresholds from the reference acquisition, and detectRespMotionFast makes
the hold/open decision the boards wait on. SecondaryWindow is the manual threshold
picker, used only from the disabled branch of identifyRefWf.
"""

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets, QtCore

from histotripsy.utils.clientObjects.constants import COLORS
from histotripsy.utils.clientObjects.enums import USER_PROC_MSG_CASE
from histotripsy.utils.clientObjects.structures import FMSG_t
from histotripsy.utils.plotting import BasicPlotter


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
      cycleAmps[g] = np.sum((self.refRespWf.astype(np.int32)-self.refRespDataWfs[g,:,:])**2)
    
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
      wfsSumAmp[plsN] = np.sum((self.refRespDataWfs - self.refRespDataWfs[plsN].astype(np.int32))**2)
    
    self.refRespWfNum = np.argmin(wfsSumAmp)
    self.refRespWf = np.copy(self.refRespDataWfs[self.refRespWfNum])
    # print(f"Ref wfs {self.refRespWf[:8, 0]}, {self.refRespWf[:8, 100]}")
    cycleAmps = np.zeros(self.numRefPulses)
    for g in range(self.numRefPulses):
      cycleAmps[g] = np.sum((self.refRespWf.astype(np.int32)-self.refRespDataWfs[g])**2)
    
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
  def _resumeAfterRefWfLoad(self) -> None:
    """Send the realtime resume the backend drops after a reference-waveform load.

    setLongtermRefWf from inside a host-reply callback makes the backend
    broadcast a TALKBACK resume, which clears the pulse's realtime-resume debt
    (sukesChip backend/ArrayAndSocketDefsAndSetupFunctions.py:829). The reply sent
    after the callback is then suppressed (backend/UserProcMsgHandler.py:121) and
    the receive boards never leave the pulse: executeCommand hangs with no error.
    This case is broadcast unconditionally (UserProcMsgHandler.py:150). Remove it
    once sukesChip only clears the debt on a realtime resume, or the boards get two.

    :returns: None
    """
    msg = FMSG_t()
    msg.u8[0] = USER_PROC_MSG_CASE.CASE_DATA_PROC_RESULTS_TRANSFER_COMPLETE_WAIT_FOR_FULL_WFS
    self.dataProc._notifyBackend(msg)

  def identifyRefWf(self):
    print("identifying ref wf")
    refRespDataWfs = np.load(self.cSavedFileName)["wfs"][:,self.dataProc.rcvIdx,:]
    # differences are widened to int32 below: int16 squares wrap above 181 counts
    numRefPulses = refRespDataWfs.shape[0]
    motion_detect_std_threshold = 1

    wfsSumAmp = np.zeros(numRefPulses)
    tMax = np.zeros(numRefPulses)
    for plsN in range(numRefPulses):
      wfsSumAmp[plsN] = np.sum((refRespDataWfs - refRespDataWfs[plsN].astype(np.int32))**2)
    
    refRespWfNum = np.argmin(wfsSumAmp)
    self.refRespWf = np.copy(refRespDataWfs[refRespWfNum])
    # print(f"Ref wfs {self.refRespWf[:8, 0]}, {self.refRespWf[:8, 100]}")
    cycleAmps = np.zeros(numRefPulses)
    for g in range(numRefPulses):
      cycleAmps[g] = np.sum((self.refRespWf.astype(np.int32)-refRespDataWfs[g])**2)
    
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
    self._resumeAfterRefWfLoad()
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
      self._resumeAfterRefWfLoad()
      self.curIdx = 0
      self.tLast = np.ones(430)*2
      self.syncBrokeFlag.value = 0


  def detectRespMotion(self):
    wfsSumAmp = np.sum((self.dataProc.data[self.dataProc.rcvIdx] - self.refRespWf.astype(np.int32))**2)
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
      cpr = self.dataProc.cliProcHeaders[bdn]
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
      cpr = self.dataProc.cliProcHeaders[bdn]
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
    cpr = self.dataProc.cliProcHeaders[0].host_data_ops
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
