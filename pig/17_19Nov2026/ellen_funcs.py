"""Gain, collapse-receive, threshold and pulse-echo functions (Ellen) for TREATMENTScript_20261117.

A mixin: TREATMENTFuncs inherits these methods, so they are called as
``treatFuncs.ellen_*()`` and use its ``self.t``, reference-waveform command and
respiratory gate.
"""

import datetime
import glob
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import scipy.signal

SCRIPT_DIR = os.path.dirname(__file__)

# Root of everything the ellen_* functions save; one subdirectory per function.
ELLEN_DIR = "/Users/joel/research/treatment_script/pig/17_19Nov2026/save_data/ellen/"


def view_gain_data(gaindata: np.ndarray) -> None:
  """Step through the ellen_setGain pulses as dB images, last pulse first.

  Blocks: each pulse is shown with plt.show() and the next appears when it is closed.

  :param gaindata: DC-removed waveforms returned by ellen_setGain
  :type gaindata: (n_pls, n_ele, n_sample), ADC counts
  :returns: None
  """
  START_T = 310
  END_T = 380
  gaindata = np.abs(gaindata)
  gaindata = 20 * np.log10(gaindata)
  plt.figure(figsize=(12,9))
  for i in reversed(range(gaindata.shape[0])):
    plt.imshow(gaindata[i,:,:],aspect='auto',extent=(START_T, END_T, 260,0),interpolation='none',vmin=0,vmax=60)
    plt.title(str(i) + ' pulse, max: ' + str(np.max(np.abs(gaindata[i,:,:]))))
    plt.colorbar()
    plt.show()


def view_ace_data(ace: np.ndarray) -> None:
  """Step through the ellen_rcvCol pulses as dB images, last pulse first.

  Blocks: each pulse is shown with plt.show() and the next appears when it is closed.

  :param ace: log-magnitude waveforms returned by ellen_rcvCol
  :type ace: (n_pls, n_ele, n_sample), dB re 1 ADC count
  :returns: None
  """
  for i in reversed(range(ace.shape[0])):
    plt.figure(figsize=(12,9))
    plt.imshow(ace[i,:,:],aspect='auto',interpolation='none',vmin=0,vmax=60,)
    plt.title('raw ACE data, max: ' + str(np.max(np.abs(ace[i,:,:]))))
    plt.colorbar()
    plt.show()


def view_pulse_echo(wfs: np.ndarray) -> None:
  """Step through the ellen_pulse_echo records as images, last record first.

  Blocks: each record is shown with plt.show() and the next appears when it is closed.

  :param wfs: DC-removed waveforms returned by ellen_pulse_echo
  :type wfs: (n_pls, n_ele, n_sample), ADC counts
  :returns: None
  """
  TIME_INDEX_CUTOFF = 500
  for i in reversed(range(wfs.shape[0])):
    plt.figure(figsize=(12,9))
    plt.imshow(wfs[i,:,TIME_INDEX_CUTOFF:],aspect='auto',interpolation='none')#,vmin=0,vmax=60,)
    plt.title('raw waveforms, max: ' + str(np.max(np.abs(wfs[:,:,TIME_INDEX_CUTOFF:]))))
    plt.colorbar()
    plt.show()


def view_correction(svdDelays: np.ndarray, svdDelays1: np.ndarray, svdAmplitudes: np.ndarray, coords: np.ndarray) -> None:
  """Show the four ellen_doSVDACEAC plots: per-pulse delays, their median, and the
  correction and amplitude over the array face.

  Blocks: each figure is shown with plt.show() and the next appears when it is closed.

  :param svdDelays: correction returned by ellen_doSVDACEAC
  :type svdDelays: (n_ele,), us
  :param svdDelays1: delays of each pulse that passed the validity checks
  :type svdDelays1: (n_valid_pls, n_ele), us
  :param svdAmplitudes: median first-singular-vector magnitude per element
  :type svdAmplitudes: (n_ele,)
  :param coords: element positions
  :type coords: (n_ele, 3), m
  :returns: None
  """
  FIG_LENGTH = 12
  FIG_WIDTH = 9

  plt.figure(figsize=(FIG_LENGTH,FIG_WIDTH))
  plt.plot(np.transpose(svdDelays1[:,:]))
  plt.ylabel(r'time delay ($\mu$s)'); plt.xlabel('channel')
  plt.title('collapse delays from all pulses')
  plt.show()

  plt.figure(figsize=(FIG_LENGTH,FIG_WIDTH))
  plt.plot(np.median(svdDelays1,axis=0))
  plt.title('median collapse delays across all pulses')
  plt.show()

  plt.figure(figsize=(FIG_LENGTH,FIG_WIDTH))
  plt.scatter(coords[:,0],coords[:,1],c=svdDelays,cmap='jet')
  plt.colorbar()
  plt.axis('equal')
  plt.ylabel(r'time delay ($\mu$s)'); plt.xlabel('channel')
  plt.show()

  plt.figure(figsize=(FIG_LENGTH,FIG_WIDTH))
  plt.scatter(coords[:,0],coords[:,1],c=svdAmplitudes/np.max(svdAmplitudes),cmap='jet')
  plt.colorbar()
  plt.axis('equal')
  plt.ylabel(r'time delay ($\mu$s)'); plt.xlabel('channel')
  plt.show()


class EllenFuncs():
  def ellen_setGain(self):
    START_T = 230 # WINDOW START TIME IN MICROSECONDS
    END_T = 500 # WINDOW END TIME IN MICROSECONDS

    N_PULSES = 20 # NUMBER OF PULSES USED TO ESTIMATE GAIN
    PRF = 1000

    CHARGE_TIME_HIGH = 3 # (us)
    CHARGE_TIME_LOW = 2 # (us)

    VAR_ATTN_ON = 0

    SAMPLE_FREQ = 12.5e6

    VOLTAGE = 80
    # gain stuff

    DC_GAIN_MARGIN = .8
    GAIN_MAX_DB = 31.875 # (dB) highest gain the boards accept; beginDataAcq rejects more


    # save settings
    FILEPATH = ELLEN_DIR + "setGain/"
    os.makedirs(FILEPATH, exist_ok=True)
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
          with modLoop.beginIf(name="setGain_if",conds=self.t.condNotModulo('mod2',2)) as cond0:
            with cond0.beginSyncCmd(name="setGain_ct_high") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[0])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: setGain',
                  gain=-5) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)
          with modLoop.beginElse(name="setGain_else") as cond1:
            with cond1.beginSyncCmd(name="setGain_ct_low") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[1])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: setGain',
                  gain=-5) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)

    self.t.executeCommand('outerLoop')


    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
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
    dc_gain_db = min(max(20 * np.log10(gain) - 5, -5), GAIN_MAX_DB)

    print('Gain set to: ', dc_gain_db)
    np.save(gain_filename,dc_gain_db)
    np.save(FILEPATH + "current_gain.npy",dc_gain_db)

    return gaindata


  def ellen_rcvCol(self,gainVal=0):
    START_T = 200 # COLLAPSE WINDOW START TIME IN MICROSECONDS
    END_T =  500 # COLLAPSE WINDOW END TIME IN MICROSECONDS
    N_PULSES = 20 # NUMBER OF PULSES FOR RECEIVING ACE SIGNALS
    PRF = 1000

    CHARGE_TIME_HIGH = 3 # (us)
    CHARGE_TIME_LOW = 2 # (us)

    VAR_ATTN_ON = 0

    SAMPLE_FREQ = 12.5e6

    VOLTAGE = 80

    DO_USE_CURRENT_GAIN_VAL = 1 # LOAD GAIN VAL FROM FILE 'current_gain.npy'

    # plotting
    DO_PLOT_ACE_DATA = False

    # save settings
    FILEPATH = ELLEN_DIR + "rcvCol/"
    os.makedirs(FILEPATH, exist_ok=True)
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
      gain = np.round(np.load(ELLEN_DIR + "setGain/current_gain.npy"),2)
      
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
          with modLoop.beginIf(name="rcvCol_if",conds=self.t.condNotModulo('mod2_2',2)) as cond0:
            with cond0.beginSyncCmd(name="rcvCol_ct_high") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[0])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: rcvCol',
                  gain=gain) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)
          with modLoop.beginElse(name="rcvCol_else") as cond1:
            with cond1.beginSyncCmd(name="rcvCol_ct_low") as cmd:
              cmd.fireAt(loc=(0,0,0), units='mm', ct_usec=charge_times[1])
              cmd.at_usec(START_T)
              cmd.beginDataAcq(
                  duration_usec=duration,
                  sampling_freq=SAMPLE_FREQ,
                  transfer_data='after_loop: rcvCol',
                  gain=gain) #FIRE 10 PULSES AT LOWEST POSSIBLE GAIN SETTING TO THEN SCALE UP
              cmd.at_sec(1/PRF)

    self.t.executeCommand('outerLoop1')
    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
    for fname in fnames:
    
      os.rename(dst=FILEPATH + "outdata.npz", src=fname)

    ace = np.load(FILEPATH + "outdata.npz")["wfs"]
    ace = ace - np.mean(ace,axis=2)[:,:,np.newaxis] # subtract DC offset
    np.save(FILEPATH + "current_ace_file_collapse.npy",ace)
    np.save(ace_filename,ace)

    savedict = {"START_T": START_T, "END_T": END_T, "N_PULSES": N_PULSES, "PRF": PRF, "VOLTAGE": VOLTAGE, "CHARGE_TIME": charge_times, "SAMPLE_FREQ": SAMPLE_FREQ, "GAIN": gain}
    np.save(ace_meta_filename, savedict)


    if (np.max(ace) > 2047) or (np.min(ace) < -2047):
     print('Data are clipping on channels: ',np.unique(np.transpose(np.logical_or(ace < -2047, ace > 2047).nonzero())[:,1]))
     print('Data are clipping on pulses: ', np.unique(np.transpose(np.logical_or(ace < -2047, ace > 2047).nonzero())[:,0]))


    ace = np.abs(ace)
    ace = 20 * np.log10(ace, where=ace>0)
    return ace

  


  def ellen_doSVDACEAC(self):
    """Aberration-correction delays from the last ellen_rcvCol acquisition, by SVD of
    the collapse signal; writes the current_correction.npy that ellen_measThresh loads.

    Reads rcvCol/outdata.npz, so run ellen_rcvCol first. Computation only: nothing is
    fired. If no pulse passes the cavitation and validity checks the result is all
    NaN, and it is still saved.

    :returns: (svdDelays, svdDelays1, svdAmplitudes, coords), the arguments of
      view_correction; svdDelays is the saved correction
    :rtype: tuple of ndarray: (n_ele,) us, (n_valid_pls, n_ele) us, (n_ele,), (n_ele, 3) m
    """
    # SET THINGS HERE
    ########################################################################

    # ace data processing stuff
    SAMP_FREQ = 12.5e6
    WINDOW_WIDTH = 6e-6 # time duration of the SVD delay detection window
    NUM_NEIGHBORS = 15 # neighborhood size for outlier detection
    PHASE_WRAP_CUTOFF_RATIO = 1 # (times pi)

    # input: raw waveforms left by ellen_rcvCol
    ACE_FILENAME = ELLEN_DIR + "rcvCol/outdata.npz"

    # output filename:
    FILEPATH = ELLEN_DIR + "rcvCol/"
    FILENAME = 'spot6' # will be appended with date, time, and file type

    print('Data will be saved with header "' + FILENAME + '"')

    ########################################################################

    coords = np.asarray(self.t.arrayCoords)[:260,:]  # (n_ele, 3) m


    neighbors = np.zeros((coords.shape[0], NUM_NEIGHBORS))
    neighborhood = np.zeros((coords.shape[0], NUM_NEIGHBORS + 1))
    for element in range(coords.shape[0]):
        dists = np.sqrt((coords[:,0] - coords[element,0])**2 + (coords[:,1] - coords[element,1])**2 + (coords[:,2] - coords[element,2])**2)

        neighbors[element,:] = np.argsort(dists)[1:(NUM_NEIGHBORS + 1)]
        neighborhood[element,:] = np.argsort(dists)[:(NUM_NEIGHBORS + 1)]


    aceData = np.load(ACE_FILENAME)["wfs"]


    fs = SAMP_FREQ
    time = np.arange(0, np.shape(aceData)[2])/fs

    aceData = aceData - np.mean(aceData,axis=2)[:,:,np.newaxis] # subtract DC offset
    aceData = aceData[:,:260,:] # leave out nonexistent channels


    clipped = np.unique(np.where(np.abs(aceData)>2047)[0])
    notclipped=np.ones(aceData.shape[0]).astype('bool')
    notclipped[clipped]=False
    aceData = aceData[notclipped,:,:]

    npulses = np.shape(aceData)[0]


    if(len(clipped)>0):
      print('ACE data are clipped.')


    envelope = np.abs(scipy.signal.hilbert(aceData,axis=2))
    envelopeSum = np.sum(envelope,axis=1)

    aceData1 = np.zeros((int(aceData.shape[0]/2),aceData.shape[1],aceData.shape[2]))
    for i in range(int(aceData.shape[0]/2)):
        aceData1[i,:] = aceData[2*i,:,:] - aceData[2*i+1,:,:] * np.sum(envelopeSum[2*i,:])/np.sum(envelopeSum[2*i+1,:])

    window_width = np.round(WINDOW_WIDTH * fs / 2)

    coherence_factor = np.divide(np.sum(aceData1,axis=1)**2, np.sum(aceData1**2,axis=1))


    pks = np.argmax(coherence_factor,axis=1)


    windows = np.zeros((aceData1.shape[0],2))
    windows[:,0] = pks - window_width
    windows[:,1] = pks + window_width
    windows  = windows.astype('int')

    valid_windows = windows[:,0] > 0
    valid_windows = valid_windows & (windows[:,1] < aceData1.shape[2])
    windows = windows[valid_windows,:]

    aceData1 = aceData1[valid_windows,:,:]
    aceDataSum = np.sum(aceData1,axis=1)

    hb = scipy.signal.hilbert(aceData1,axis=2)
    envelope = np.abs(hb)
    envelopeSum = np.sum(envelope,axis=1)


    for pulse in range(aceData1.shape[0]):
        envelopeSumWindowed = envelopeSum[pulse,windows[pulse,0]:windows[pulse,1]]

        peak = np.max(envelopeSumWindowed)
        peak_id = np.argmax(envelopeSumWindowed)

        window_start = peak_id - window_width + windows[pulse,0]
        window_end = peak_id + window_width + windows[pulse,0]
        windows[pulse,0] = np.copy(window_start)
        windows[pulse,1] = np.copy(window_end)

    valid_windows = windows[:,0] > 0
    valid_windows = valid_windows & (windows[:,1] < aceData1.shape[2])
    windows = windows[valid_windows,:]
    aceData1 = aceData1[valid_windows,:]
    hb = hb[valid_windows,:]

    hasCavitation = np.zeros(np.shape(hb)[0]).astype('bool')
    svdLaws = np.zeros((aceData1.shape[0],aceData1.shape[1]),dtype = 'complex')
    for pulse in range(np.shape(hb)[0]):
        (u,s,vh) = np.linalg.svd(hb[pulse,:,windows[pulse,0]:windows[pulse,1]])
        if (s[0] > (2 * s[1])):
            hasCavitation[pulse] = True
        svdLaws[pulse,:] = u[:,0]

    print(str(np.sum(hasCavitation)) + ' pulse(s) had cavitation.')

    ### SVD
    svdAmplitudes = np.abs(svdLaws)
    svdDelays = np.angle(svdLaws)

    for pulse in range(svdDelays.shape[0]):
        delays = np.copy(svdDelays[pulse,:])
        medians = np.zeros(svdDelays.shape[1])
        stds = np.zeros(svdDelays.shape[1])
        print(svdDelays.shape[1],delays.shape)
        for element in range(svdDelays.shape[1]):
            medians[element] = np.median(delays[neighbors[element].astype('int')])
            stds[element] = np.std(delays[neighbors[element].astype('int')])

        differences_to_local_median = delays - medians
        outliers = np.abs(differences_to_local_median) > (np.median(differences_to_local_median) + 3 * np.std(differences_to_local_median))

        for outlier in np.arange(svdDelays.shape[1])[outliers]:
            delays[outlier] = medians[outlier]
        delays = delays - np.median(delays)

        while(np.sum(np.abs(delays) > PHASE_WRAP_CUTOFF_RATIO *np.pi)>0):

            delays[delays > PHASE_WRAP_CUTOFF_RATIO*np.pi] = delays[delays > PHASE_WRAP_CUTOFF_RATIO*np.pi] - 2 * np.pi
            delays[delays < -PHASE_WRAP_CUTOFF_RATIO*np.pi] = delays[delays < -PHASE_WRAP_CUTOFF_RATIO*np.pi] + 2 * np.pi
            delays = delays - np.median(delays)

        svdDelays[pulse,:] = np.copy(delays)
    svdDelays = 1e6 * svdDelays / 750e3 / (2*np.pi)

    valid_corrections = np.copy(hasCavitation)


    for pulse in range(svdDelays.shape[0]):

        delays = np.copy(svdDelays[pulse,:])

        medians = np.zeros(aceData1.shape[1])

        for element in range(aceData1.shape[1]):
            medians[element] = np.median(delays[neighbors[element].astype('int')])


        # remove pulses containing phase jumps

        if np.sum(np.abs(medians-np.median(medians)) > 1.25) > int(.05 * aceData1.shape[1]):

            valid_corrections[pulse] = False



        if np.sum(np.abs(np.diff(delays,prepend=0)) >= 1.25) > int(.05 * aceData1.shape[1]):

            valid_corrections[pulse] = False

        num_outliers = np.sum(np.abs(delays-np.median(delays)) > 1.25/2)

        # remove pulses with too many outliers
        if(num_outliers > int(.05 * aceData1.shape[1])):
            valid_corrections[pulse] = False

    valid_correction_ids = np.arange(valid_corrections.shape[0])[valid_corrections]
    svdDelays1 = svdDelays[valid_corrections,:]
    svdAmplitudes = svdAmplitudes[valid_corrections,:]
    svdAmplitudes = np.median(svdAmplitudes,axis=0)
    print(str(np.sum(valid_corrections)) + ' correction(s) were valid.')

    svdDelays = -np.median(svdDelays1,axis=0)
    svdDelays = np.max(svdDelays) - svdDelays
    np.save(FILEPATH + 'current_correction.npy',svdDelays)
    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")
    np.save(FILEPATH + FILENAME + '_correction_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy',svdDelays)

    return svdDelays, svdDelays1, svdAmplitudes, coords


  def ellen_measThresh(self):
    # SET THINGS HERE
    ########################################################################

    # set true to use the most recent correction, saved in 'current_correction_file.npy'
    DO_USE_CURRENT_FILE = 0

    # if above is set to false, then load correction file specified by:
    CORRECTION_FILENAME = ELLEN_DIR + "rcvCol/current_correction.npy"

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
    FILEPATH = ELLEN_DIR + "measThresh/"
    os.makedirs(FILEPATH, exist_ok=True)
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
                          gain = GAINS[voltage])
            cmd.at_sec(1/PRF)

        self.t.executeCommand(f"{ac_cond}AC{VOLTAGES[voltage]}")
        fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
        for fname in fnames:
          os.rename(fname,filename)


  def ellen_measThresh_noAC(self):
    """ellen_measThresh without aberration correction: one pass per voltage, and no
    correction file is read.

    Loop names carry a measThresh_ prefix so this can run in the same session as
    ellen_measThresh; saved file names keep its ``_threshdata_noAC_`` form.
    """
    # SET THINGS HERE
    ########################################################################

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
    FILEPATH = ELLEN_DIR + "measThresh/"
    os.makedirs(FILEPATH, exist_ok=True)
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

    duration = (END_T - START_T)*1e-6

    self.t.setVarAttenRestLvl(DO_TURN_ON_ATTEN) #TURN ON VARIABLE ATTENUATOR


    self._insertGetAndGenerateReferenceWaveformsCommands()
    for voltage in range(len(VOLTAGES)):
      self.t.setPowerSupplyVoltage(VOLTAGES[voltage])
      for ac_cond in ["no"]:
        currentDateAndTime = datetime.datetime.now()
        currentTime = currentDateAndTime.strftime("%H:%M:%S")
        if(IS_EFS):
          filename = FILEPATH + FILENAME + f'_threshdata_{ac_cond}AC_' + 'efs_' + 'locX' + str(LOCATION_X) + '_locY' + str(LOCATION_Y) + '_locZ' + str(LOCATION_Z) + '_' + str(VOLTAGES[voltage]) + 'V_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npy'
        else:
          filename = FILEPATH + FILENAME + f'_threshdata_{ac_cond}AC_' + 'mfs_' + 'locX' + str(LOCATION_X) + '_locY' + str(LOCATION_Y) + '_locZ' + str(LOCATION_Z) + '_' + str(VOLTAGES[voltage]) + 'V_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npz'

        # self._insertGetAndGenerateReferenceWaveformsCommands(doUpload=False)
        with self.t.startLoop(name=f"measThresh_{ac_cond}AC{VOLTAGES[voltage]}", endVal=N_PULSES) as ac_loop:
          self.detectRespiratoryMotion(
            parent_cmd =          ac_loop,
            parent_name =         f"measThresh_{ac_cond}AC{VOLTAGES[voltage]}")
          with ac_loop.beginSyncCmd() as cmd:
            if(IS_EFS):
              cmd.fireAt(loc=(LOCATION_X,LOCATION_Y,LOCATION_Z), units='mm',ct_usec=CHARGE_TIME)
            else:
              cmd.fireAt(loc=(0,0,0), units='mm',ct_usec=CHARGE_TIME)
            cmd.at_usec(START_T)
            cmd.beginDataAcq(duration=duration,
                          sampling_freq=SAMPLE_FREQ,
                          match_firing_phase=0,
                          transfer_data="after_loop",
                          gain = GAINS[voltage])
            cmd.at_sec(1/PRF)

        self.t.executeCommand(f"measThresh_{ac_cond}AC{VOLTAGES[voltage]}")
        fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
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

    VOLTAGE = 40 # V
    CHARGE_TIME = 3 # us

    FILEPATH = ELLEN_DIR + "resp_cycle/"
    os.makedirs(FILEPATH, exist_ok=True)
    FILENAME = FILEPATH + "spot1"

    ##########################################################################
    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")

    npulses = int(PRF * DURATION)
    duration = (END_T - START_T)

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
                      gain=GAIN)
        cmd.at_sec(1/PRF)

    self.t.executeCommand('pls')

    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
    if len(fnames) > 1:
      print("SO MANY FNAMES")
    for fname in fnames:
      os.rename(fname, FILENAME + '_' + os.path.basename(fname)[:-4] + '_resp_' +  str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npz')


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

    FILEPATH = ELLEN_DIR + "pulse_echo/"
    os.makedirs(FILEPATH, exist_ok=True)
    FILENAME = FILEPATH + "test_varAttnOff"


    #########################
    duration = (END_T - START_T)

    nEls = self.t.nEls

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
    with self.t.startLoop(name='pulse_echo_outer', endVal=1) as outer:
      self.detectRespiratoryMotion(
        parent_cmd =          outer,
        parent_name =         "pulse_echo_outer"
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
    self.t.executeCommand('pulse_echo_outer',terminate_on_completion=0)
      
    print('the program has ended')

    t2 = time.time()
    time.sleep(.1)

    currentDateAndTime = datetime.datetime.now()
    currentTime = currentDateAndTime.strftime("%H:%M:%S")
    raw_filename = FILENAME + '_outdata_' + str(currentDateAndTime.year) + '_' + str(currentDateAndTime.month) + '_' + str(currentDateAndTime.day) + '_' + currentTime + '.npz'

    # the file number depends on what ran earlier in the session, so glob for it
    fnames = glob.glob(f"{SCRIPT_DIR}/outdata*")
    if len(fnames) > 1:
      print("SO MANY FNAMES")
    os.rename(fnames[0], raw_filename)

    wfs = np.load(raw_filename)["wfs"]
    wfs = wfs - np.mean(wfs,axis=2)[:,:,np.newaxis] # subtract DC offset
    print(wfs.shape)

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
