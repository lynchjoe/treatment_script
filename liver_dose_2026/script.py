import numpy as np
import h5py
import matplotlib.pyplot as plt
import glob
import itertools

from histotripsy.server import Transducer
from histotripsy.utils.geometry.steering import HCP
from histotripsy.utils.plotting.dataFiles import TreatmentMetaData

# The prescription. These live at module scope because the plot and the
# treatment have to describe the same volume -- a box drawn from a second
# copy of these numbers will keep looking right after the treatment has
# quietly moved.
CLOUD       = np.array([3.0, 2.0, 2.0])     # mm, bubble cloud xyz size
OVERLAP     = 0.30                          # of the cloud, shared with each neighbor
VOLUME      = np.array([10.0, 10.0, 10.0])  # mm, prescribed treatment volume
ORIGIN      = np.zeros(3)                   # mm, center of that volume
SEED        = 42                            # keeps the shuffle reproducible

def steering_locs() -> np.ndarray:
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

def plot_treatment_region(locs: np.ndarray,
                          volume: np.ndarray = VOLUME,
                          origin: np.ndarray = ORIGIN) -> plt.Figure:
    """Scatter the steering locations inside the prescribed volume.

    Points are colored by their index in locs, which is the order the array
    fires them. With random_order=True that coloring should look like noise;
    visible layering means the shuffle did not take, and the treatment would
    deposit dose face by face rather than spreading it over the volume.

    :param locs: steering locations, shape (n_loc, 3), in mm
    :type locs: np.ndarray with dtype=np.float64

    :param volume: xyz extent of the prescribed treatment volume, in mm
    :type volume: np.ndarray with shape (3,)

    :param origin: center of the prescribed volume, in mm
    :type origin: np.ndarray with shape (3,)

    :returns: the figure, not shown, so a caller can save it instead
    :rtype: plt.Figure
    """
    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")

    order = np.arange(len(locs))                    # (n_loc,)
    pts = ax.scatter(locs[:, 0], locs[:, 1], locs[:, 2],
                     c=order, cmap="viridis", s=18, depthshade=False)
    fig.colorbar(pts, ax=ax, pad=0.12, shrink=0.7, label="firing order")

    # the box is drawn from its 8 corners: an edge is any corner pair
    # differing in exactly one coordinate
    lo, hi = origin - 0.5*volume, origin + 0.5*volume
    corners = np.array(list(itertools.product(*zip(lo, hi))))    # (8, 3)
    for a, b in itertools.combinations(range(8), 2):
        if np.count_nonzero(corners[a] != corners[b]) == 1:
            ax.plot(*zip(corners[a], corners[b]),
                    color="k", linewidth=0.8, alpha=0.4)

    # box_aspect from the prescription, so an anisotropic volume looks
    # anisotropic rather than being stretched back into a cube. It is handed a
    # tuple deliberately: set_box_aspect renormalizes an ndarray argument IN
    # PLACE, which silently rescaled VOLUME itself when the array was passed.
    ax.set_box_aspect(tuple(volume))

    # pad the limits so the wireframe reads as the prescribed region instead of
    # coinciding with, and hiding behind, the axes frame
    pad = 0.08*volume
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])

    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.set_title(f"{len(locs)} locations in "
                 f"{volume[0]:g} x {volume[1]:g} x {volume[2]:g} mm")

    fig.tight_layout()
    return fig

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

if __name__ == "__main__":
    md = TreatmentMetaData(
        patient_id="liver_dose_PPL_test",
        loc_id="00",
        project="dose_monitoring",
        technician_name="joseph",
        treatment_type="ex_vivo",
        species="cow",
        target="healthy_cow",
    )

    t = Transducer()
    t.userClass.saveDir = "/Users/joel/research/treatment_script/live_dose_2026/save_data"
    t.userClass.saveH5 = True
    t.userClass.treatmentMeta = md

    t.connectToFpgas()
    t.setActiveTransducers(np.arange(0, t.nEls, 1, dtype=np.int16))

    t.connectToPowerSupply()
    t.setPowerSupplyVoltage(60)
    t.setPowerSupplyCurrent(5)
    t.enablePowerSupplyOutput()

    locs = steering_locs()
    # plot_treatment_region(locs); plt.show()
    t.uploadSteeringLocs(locs)


    test_pressure(t)

    # test_dataAcq(t)

    # volume_treatment(t, locs)

    


