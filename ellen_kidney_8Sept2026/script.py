import numpy as np
import h5py
import matplotlib.pyplot as plt
import glob

from histotripsy.server import Transducer
from histotripsy.utils.geometry.steering import HCP
from histotripsy.utils.plotting.dataFiles import TreatmentMetaData

def steering_locs() -> np.ndarray:
    CLOUD       = np.array([3.0, 2.0, 2.0])     # mm, bubble cloud xyz size
    OVERLAP     = 0.30                          # of the cloud, shared with each neighbor
    VOLUME      = np.array([15.0, 15.0, 15.0])  # mm, prescribed treatment volume
    ORIGIN      = np.zeros(3)                   # mm, center of that volume
    SEED        = 42                            # keeps the shuffle reproducible

    # point_spacing is the HCP nearest-neighbor distance, so spacing the clouds
    # at (1 - OVERLAP) of their own size leaves every neighbor overlapping by
    # OVERLAP. xyzstretch carries the anisotropy: divided through by CLOUD the
    # lattice is a plain HCP, so the 50% holds in all three directions and not
    # just along the axes.
    SPACING     = CLOUD * (1.0 - OVERLAP)       # mm, (1.5, 1.0, 1.0)

    return HCP().genPts(
        point_spacing   = 1.0,
        xyzstretch      = SPACING,
        steering_dims   = VOLUME,
        origin          = ORIGIN,
        bubble_radii    = CLOUD / 2,
        shape           = "cube",
        random_order    = True,
        rng_seed        = SEED
    )

def volume_treatment(t: Transducer, locs: np.ndarray) -> None:
    N_LOC       = len(locs)
    PPL         = 30

    P_TREAT     = 50                                # MPa
    PRF_TREAT   = 300                               # Hz
    ELE_TREAT   = np.arange(t.nEls, dtype=int)

    P_BURST     = 0.1*P_TREAT                       # MPa
    N_BURST     = 7
    PRF_BURST   = 6e3                               # Hz
    ELE_BURST   = np.arange(t.nEls, dtype=int)

    ACQ_DELAY   = 150                               # us
    ACQ_DUR     = 400                               # us
    ACQ_FREQ    = 5e6                               # Hz
    ACQ_GAIN    = 0

    with t.startLoop(name="ppl_loop", endVal=PPL) as ppl_loop:
        with ppl_loop.startLoop(name="s_loop", endVal=N_LOC) as s_loop:
            with s_loop.beginSyncCmd(name="s1") as s1:
                s1.at_usec(0)
                s1.fireAt(          # Coalesce
                    loc             = "s_loop",
                    pressure        = P_BURST,
                    burst_count     = N_BURST,
                    burst_prf       = PRF_BURST,
                    elements        = ELE_BURST
                )
                s1.at_sec( int(N_BURST/PRF_BURST) )

            with s_loop.beginSyncCmd(name="s2") as s2:
                s2.at_usec(0)
                s2.fireAt(          # Treat
                    loc             = "s_loop",
                    pressure        = P_TREAT,
                    elements        = ELE_TREAT
                )
                # s2.at_usec(ACQ_DELAY)
                s2.beginDataAcq(
                    duration_usec       = ACQ_DUR,
                    sampling_freq       = ACQ_FREQ,
                    transfer_data       = "after_loop",
                    start_wrt_nuc       = -50e-6,
                    match_firing_phase  = 2,
                    gain                = ACQ_GAIN
                )
                s2.at_sec( 1.0 / PRF_TREAT - int(N_BURST/PRF_BURST) )

    t.executeCommand(name="ppl_loop", return_now=0)

def test_pressure(t: Transducer) -> None:
    PPL         = 1000

    P_TREAT     = 40 # MPa
    PRF_TREAT   = 300 # Hz
    ELE_TREAT   = np.arange(t.nEls, dtype=int)

    with t.startLoop(name="ppl_loop", endVal=PPL) as ppl_loop:
        with ppl_loop.beginSyncCmd(name="s1") as s1:
            s1.at_usec(0)
            s1.fireAt(          # Treat
                loc             = (0.0, 0.0, 0.0),
                pressure        = P_TREAT,
                elements        = ELE_TREAT
            )
            s1.at_sec(1.0 / PRF_TREAT)

    t.executeCommand(name="ppl_loop", return_now=0)

def test_dataAcq(t: Transducer) -> None:
    PPL         = 10

    P_TREAT     = 50 # MPa
    PRF_TREAT   = 300 # Hz
    ELE_TREAT   = np.arange(t.nEls, dtype=int)

    ACQ_DELAY   = 150 # us
    ACQ_DUR     = 400 # us
    ACQ_FREQ    = 5e6 # Hz
    ACQ_GAIN    = 0

    a = [(1.0, 1.0, 0.0)] * 10
    locs = np.array(a)
    t.uploadSteeringLocs(locs)

    with t.startLoop(name="ppl_loop", endVal=locs.shape[0]) as ppl_loop:
        with ppl_loop.beginSyncCmd(name="s1") as s1:
            s1.at_usec(0)
            s1.fireAt(          # Treat
                loc             = "ppl_loop",
                pressure        = P_TREAT,
                elements        = ELE_TREAT
            )
            # s1.at_usec(ACQ_DELAY)
            s1.beginDataAcq(
                duration_usec       = ACQ_DUR,
                sampling_freq       = ACQ_FREQ,
                transfer_data       = "after_loop",
                start_wrt_nuc       = -50e-6,
                match_firing_phase  = 2,
                gain                = ACQ_GAIN
            )
            s1.at_sec(1.0 / PRF_TREAT)

    t.executeCommand(name="ppl_loop", return_now=0)

    
# First lesion -> 0, -20, 25 

if __name__ == "__main__":
    md = TreatmentMetaData(
        patient_id="MRE_test02",
        loc_id="03",
        project="MRE",
        technician_name="ellen",
        treatment_type="ex_vivo",
        species="cow",
        target="healthy_kidney",
    )

    t = Transducer()
    t.userClass.saveDir = "/Users/joel/research/treatment_script/ellen_kidney_8Sept2026/save_data/14sept26"
    t.userClass.saveH5 = True
    t.userClass.treatmentMeta = md

    t.connectToFpgas()
    t.setActiveTransducers(np.arange(0, t.nEls, 1, dtype=np.int16))

    t.connectToPowerSupply()
    t.setPowerSupplyVoltage(60)
    t.setPowerSupplyCurrent(5)
    t.enablePowerSupplyOutput()

    locs = steering_locs()
    t.uploadSteeringLocs(locs)


    # test_pressure(t)

    # test_dataAcq(t)

    volume_treatment(t, locs)

    


