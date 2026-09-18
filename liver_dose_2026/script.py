import numpy as np
import h5py
import matplotlib.pyplot as plt
import glob
import itertools
from pathlib import Path

from histotripsy.server import Transducer
from histotripsy.utils.geometry.steering import HCP
from histotripsy.utils.plotting.dataFiles import TreatmentMetaData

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

SAVE_DIR = Path("/Users/joel/research/treatment_script/liver_dose_2026/save_data")

# ========== Volume ========== 
CLOUD       = np.array([2.0, 2.0, 4.0])     # mm, bubble cloud xyz size
OVERLAP     = 0.33                          # of the cloud, shared with each neighbor
VOLUME      = np.array([15.0, 15.0, 15.0])  # mm, prescribed treatment volume
ORIGIN      = np.zeros(3)                   # mm, center of that volume
SEED        = 42                            # keeps the shuffle reproducible
locs = steering_locs()
N_LOC       = len(locs)
PPL         = 15

# ========== Power Supply ========== 
PS_VOLTAGE = 65         # V
PS_CURRENT = 5          # A

# ========== Treatment Params ========== 
P_TREAT     = 40        # MPa
PRF_TREAT   = 500       # Hz
ELE_TREAT   = np.arange(260, dtype=int)

# coalesce params
P_BURST     = 0.1*P_TREAT   # MPa
N_BURST     = 7
PRF_BURST   = 6e3           # Hz
ELE_BURST   = np.arange(260, step=10, dtype=int)

ACQ_DELAY   = 150           # us
ACQ_DUR     = 400           # us
ACQ_FREQ    = 5e6           # Hz
ACQ_GAIN    = 3

def transducer_startup(saveH5: bool, md: TreatmentMetaData) -> Transducer:
    t = Transducer()
    t.userClass.saveDir = "/Users/joel/research/treatment_script/liver_dose_2026/save_data"
    t.userClass.saveH5 = saveH5
    t.userClass.treatmentMeta = md

    t.connectToFpgas()
    t.setActiveTransducers(np.arange(0, t.nEls, 1, dtype=np.int16))

    t.connectToPowerSupply()
    t.setPowerSupplyVoltage(PS_VOLTAGE)
    t.setPowerSupplyCurrent(PS_CURRENT)
    t.enablePowerSupplyOutput()

    
    t.uploadSteeringLocs(locs)
    t.setVarAttenRestLvl(1)

    return t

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
                s1.at_sec( N_BURST/PRF_BURST )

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
                s2.at_sec( 1.0 / PRF_TREAT - N_BURST/PRF_BURST )

    t.executeCommand(name="ppl_loop", return_now=0)

def test_pressure(t: Transducer) -> None:
    PPL         = 100000
    P_TREAT     = 40                                # MPa
    PRF_TREAT   = 200                               # Hz
    ELE_TREAT   = np.arange(t.nEls, dtype=int)

    P_BURST     = 0.1*P_TREAT                       # MPa
    N_BURST     = 7
    PRF_BURST   = 6e3                               # Hz
    ELE_BURST   = np.arange(t.nEls, dtype=int)

    with t.startLoop(name="ppl_loop", endVal=PPL) as ppl_loop:
        with ppl_loop.beginSyncCmd(name="s1") as s1:
            s1.at_usec(0)
            s1.fireAt(          # Coalesce
                loc             = (0.0, 0.0, 0.0),
                pressure        = P_BURST,
                burst_count     = N_BURST,
                burst_prf       = PRF_BURST,
                elements        = ELE_BURST
            )
            s1.at_sec( N_BURST/PRF_BURST )

        with ppl_loop.beginSyncCmd(name="s2") as s2:
            s2.at_usec(0)
            s2.fireAt(          # Treat
                loc             = (0.0, 0.0, 0.0),
                pressure        = P_TREAT,
                elements        = ELE_TREAT
            )
            s2.at_sec( 1.0 / PRF_TREAT - N_BURST/PRF_BURST )

    t.executeCommand(name="ppl_loop", return_now=0)

def test_dataAcq(t: Transducer) -> None:
    PPL         = 100

    P_TREAT     = 50 # MPa
    PRF_TREAT   = 300 # Hz
    ELE_TREAT   = np.arange(t.nEls, dtype=int)

    ACQ_DELAY   = 150 # us
    ACQ_DUR     = 400 # us
    ACQ_FREQ    = 5e6 # Hz
    ACQ_GAIN    = 0

    a = [(0.0, 0.0, 0.0)] * PPL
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

def pre_flight_query(t: Transducer, locs: np.ndarray) -> None:
    """Charge time for the therapy and burst combos at the extremes of locs.

    :param t: transducer with the FPGAs connected and a pressure model loaded
    :type t: Transducer

    :param locs: steering locations, shape (n_loc, 3), in mm
    :type locs: np.ndarray with dtype=np.float64

    :returns: nothing; the table and the verdict are printed
    :rtype: None
    """
    CT_SOFT_LIMIT_S = 2.9e-6                # s, upper driver limit
    CT_MIN_LIMIT_S  = 0.13e-6               # s, lower driver limit

    # corners of the steering set's own bounding box: a corner is any choice of
    # one bound per axis, so the product of the per-axis bounds enumerates them
    lo, hi = locs.min(axis=0), locs.max(axis=0)
    box = np.array(list(itertools.product(*zip(lo, hi))))        # (8, 3)

    # snap each corner, and the center, onto the steering set; dict.fromkeys
    # drops duplicates without disturbing the order
    corner_idx = [int(np.linalg.norm(locs - c, axis=1).argmin()) for c in box]
    center_idx = int(np.linalg.norm(locs - ORIGIN, axis=1).argmin())
    query_idx = list(dict.fromkeys(corner_idx + [center_idx]))

    print(f"=== CT QUERY: {len(query_idx)} of {len(locs)} steering locations "
          f"(bounding-box corners + center) ===")
    print(f"  extents  x[{lo[0]:+.3f}, {hi[0]:+.3f}]  y[{lo[1]:+.3f}, {hi[1]:+.3f}]"
          f"  z[{lo[2]:+.3f}, {hi[2]:+.3f}] mm")
    print(f"  V={PS_VOLTAGE:.1f} V   window=[{CT_MIN_LIMIT_S*1e6:.2f}, "
          f"{CT_SOFT_LIMIT_S*1e6:.2f}] us")
    print(f"  THERAPY p={P_TREAT:.1f} MPa ({len(ELE_TREAT)} els)   "
          f"BURST p={P_BURST:.2f} MPa ({len(ELE_BURST)} els)")
    print(f"  {'idx':>6s} {'loc (mm)':>23s} {'|r|':>7s}  "
          f"{'THERAPY':>18s}  {'BURST':>18s}")

    all_ok = True
    for i in query_idx:
        loc = locs[i]
        cells = []
        for pressure, elements in ((P_TREAT, ELE_TREAT), (P_BURST, ELE_BURST)):
            ct = float(t.queryChargeTime(ps_voltage=PS_VOLTAGE,
                                         pressure=pressure,
                                         loc=tuple(loc),
                                         elements=elements).ct)
            # a query that could not be answered comes back at or below zero;
            # count it as a failure rather than letting it read as a low CT
            ok = CT_MIN_LIMIT_S <= ct <= CT_SOFT_LIMIT_S
            all_ok &= ok
            cells.append(f"{ct*1e6:7.3f} us {' OK' if ok else 'BAD'}")

        tag = "*" if i == center_idx else " "
        xyz = f"({loc[0]:+6.2f},{loc[1]:+6.2f},{loc[2]:+6.2f})"
        print(f"  {i:>6d} {xyz:>23s} {np.linalg.norm(loc):6.2f}{tag}  "
              f"{cells[0]:>18s}  {cells[1]:>18s}")

    print("  * least-steered location, standing in for the center")
    print(f"  -> {'SAFE TO USE this combo.' if all_ok else 'NOT SAFE - at least one location is out of window.'}")
    print("=====================================================================")

if __name__ == "__main__":
    md = TreatmentMetaData(
        patient_id="liver_dose_PPL_15_reg",
        loc_id="01",
        project="dose_monitoring",
        technician_name="joseph",
        treatment_type="ex_vivo",
        species="cow",
        target="healthy_cow",
    )


    t = transducer_startup(saveH5=True, md=md)

    # plot_treatment_region(locs); plt.show()
    LOC_FILE = SAVE_DIR / f"{md.patient_id}_loc{md.loc_id}.npy"
    np.save(LOC_FILE, locs)

    # pre_flight_query(t, locs)

    # test_pressure(t)

    test_dataAcq(t)

    # volume_treatment(t, locs)

    


