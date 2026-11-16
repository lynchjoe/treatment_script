"""Cluster-ping and low-pressure recording functions (Dylan) for TREATMENTScript_20261117.

A mixin: TREATMENTFuncs inherits these methods, so they are called as
``treatFuncs.dylan_*()`` and use its ``self.t``, reference-waveform command and
respiratory gate.
"""

import numpy as np
from sklearn.cluster import KMeans


class DylanFuncs():
  def dylan_pingClusters(self):
    cmd_name = "dylan_ping_clusters"
    data = self.t.arrayCoords #np.load('coords.npy')

    points = np.zeros((self.t.nEls,2))
    points[:,0] = data[:,0]
    points[:,1] = data[:,1]

    kmeans = KMeans(n_clusters=30, random_state=0, n_init=10)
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

    with self.t.startLoop(name="pingClusters_outer",endVal=10) as oloop:
      for el in range(N_ELS):
          # gate before every cluster ping, not once per pass
          self.detectRespiratoryMotion(
            parent_cmd =              oloop,
            parent_name =             "pingClusters_outer",
            check_every =             1,
            name_suffix =             f"_{el}"
          )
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

    self.t.executeCommand("pingClusters_outer")

    


  def dylan_pingClusters_scany(self):
    cmd_name = "dylan_ping_clusters"
    data = self.t.arrayCoords #np.load('coords.npy')

    points = np.zeros((self.t.nEls,2))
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

    with self.t.startLoop(name="scany_outer",endVal=1) as oloop:
      # self.detectRespiratoryMotion(
      #  parent_cmd =          oloop,
      #  parent_name =         "scany_outer")
      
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

    self.t.executeCommand("scany_outer")


  def dylan_cavi(self):
    
    VOLTAGE = 60           # V; tank test, below cavitation. 28 May 2026 pig value: 80
    CHARGE_TIME = 3.0e-6  # s; under 10 MPa at 40 V by the board pressure model. Pig value: 3e-6
    SAMP = 12.5e6
    RCV_START = 140
    DURATION = 300e-6
    PRF = 50
    GAIN = 0
    nPulses = 30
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

    points = np.zeros((self.t.nEls,2))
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

    with self.t.startLoop(name = "pingClusterRec_outer", endVal = nCycles) as oloop:

      for el in range(N_ELS):
        # gate before every cluster ping, not once per pass
        self.detectRespiratoryMotion(
          parent_cmd =          oloop,
          parent_name =         "pingClusterRec_outer",
          check_every =         1,
          name_suffix =         f"_{el}"
        )
        with oloop.beginSyncCmd(name = f"cluster_{el}") as cmd:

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

    self.t.executeCommand("pingClusterRec_outer")

  def dylan_combined(self):

    cmd_name = "dylan_combined"
    data = self.t.arrayCoords #np.load('coords.npy')

    points = np.zeros((self.t.nEls,2))
    points[:,0] = data[:,0]
    points[:,1] = data[:,1]

    kmeans = KMeans(n_clusters=30, random_state=0, n_init=10)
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
    VOLTAGE = 60
    CHARGE_TIME = 3e-6 ##0.175e-6
    mask = np.ones(260).astype('bool')  #+ np.load('spot1_collapse_mask_65.npy')

    SAMP = 12.5e6
    RCV_START = 140
    DURATION = 300e-6
    PRF = 50
    GAIN = 0

    self.t.setPowerSupplyVoltage(VOLTAGE)
    self.t.setPowerSupplyCurrent(5)
    print("SETTING PS VOLTAGE")

    sets = np.zeros((10,10))

    self._insertGetAndGenerateReferenceWaveformsCommands()

    

    with self.t.startLoop(name="pingClusters_outer",endVal=10) as oloop:
      for el in range(N_ELS):
          # gate before every cluster ping, not once per pass
          self.detectRespiratoryMotion(
            parent_cmd =              oloop,
            parent_name =             "pingClusters_outer",
            check_every =             1,
            name_suffix =             f"_{el}"
          )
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

      # cavitate      
      with oloop.startLoop(name="dylan_inner",endVal = 30) as iloop:

        with iloop.beginSyncCmd(name="dylan_sync") as cmd:
          cmd.at_usec(0)

          cmd.fireAt(loc=LOC, units='mm', ct = CHARGE_TIME)
          cmd.at_usec(td)
          cmd.setTrig(trig_num=0, duration = 10e-6)

          cmd.at_usec(RCV_START)
          cmd.beginDataAcq(
            duration = DURATION,
            sampling_freq  = SAMP,
            transfer_data = "after_loop",
            gain = GAIN )

          cmd.at_sec(1/PRF)

        self.t.executeCommand("pingClusters_outer")