import numpy as np
import h5py
import matplotlib.pyplot as plt
import glob
import io
import itertools
import sys
from contextlib import redirect_stdout
from pathlib import Path

from histotripsy.server import Transducer
from histotripsy.utils.geometry.steering import HCP
from histotripsy.utils.plotting.dataFiles import TreatmentMetaData

from damage_fit import characterize, free_path
from dose_plan import ppl_for_target

def steering_locs() -> np.ndarray:
    # point_spacing is the HCP nearest-neighbor distance, so spacing the clouds
    # at (1 - OVERLAP) of their own size leaves every neighbor overlapping by
    # OVERLAP. xyzstretch carries the anisotropy: divided through by CLOUD the
    # lattice is a plain HCP, so the 50% holds in all three directions and not
    # just along the axes.
    SPACING     = CLOUD * (1.0 - OVERLAP)       # mm, (1.34, 1.34, 2.68)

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

SAVE_DIR = Path("/Users/joel/research/treatment_script/muscle_dose_2026/save_data")

# ========== Volume ========== 
CLOUD       = np.array([2.0, 2.0, 4.0])     # mm, bubble cloud xyz size
OVERLAP     = 0.33                          # of the cloud, shared with each neighbor
VOLUME      = np.array([10.0, 10.0, 10.0])  # mm, prescribed treatment volume
ORIGIN      = np.zeros(3)                   # mm, center of that volume
SEED        = 42                            # keeps the shuffle reproducible
locs = steering_locs()
N_LOC       = len(locs)
PPL         = 812

# ========== Power Supply ========== 
PS_VOLTAGE = 65         # V
PS_CURRENT = 5          # A

# ========== Treatment Params ========== 
P_TREAT     = 50        # MPa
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
ACQ_GAIN    = 2

# ========== Characterization ==========
N_CHAR          = 2000          # pulses per characterization point
CHAR_FILES      = [             # one bulk-save .h5 per characterization point
    SAVE_DIR / "muscle_S2_99_6_loc_1_0.h5",
    SAVE_DIR / "muscle_S2_99_6_loc_2_0.h5",
    SAVE_DIR / "muscle_S2_99_6_loc_3_0.h5",
]
NUC_SAMPLE      = 250           # samples, fixed nucleation for every pulse
COLLAPSE_WINDOW = (625, 1750)   # samples, (start, stop) of the CF collapse search
TARGET_DAMAGE   = 0.99           # damage fraction a single location must reach
TARGET_SPRING   = 2             # 1: fast network, 2: slow network, None: combined
FIT_PULSES      = (0, 2000)     # pulse indices, (start, stop) fitted; None for all
FIT_SEED        = 0             # differential-evolution seed of the fits

def transducer_startup(saveH5: bool, md: TreatmentMetaData) -> Transducer:
    t = Transducer()
    t.userClass.saveDir = str(SAVE_DIR)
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

def volume_treatment(t: Transducer, locs: np.ndarray, ppl: int = PPL) -> None:
    with t.startLoop(name="ppl_loop", endVal=ppl) as ppl_loop:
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
                # s2.beginDataAcq(
                #     duration_usec       = ACQ_DUR,
                #     sampling_freq       = ACQ_FREQ,
                #     transfer_data       = "after_loop",
                #     start_wrt_nuc       = -50e-6,
                #     match_firing_phase  = 2,
                #     gain                = ACQ_GAIN
                # )
                # s2.at_sec(1.0 / PRF_TREAT)
                s2.at_sec(max(0.0, 1.0 / PRF_TREAT - N_BURST/PRF_BURST ))

    t.executeCommand(name="ppl_loop", return_now=0)

def test_pressure(t: Transducer) -> None:
    PPL         = 100000

    with t.startLoop(name="ppl_loop", endVal=PPL) as ppl_loop:
        with ppl_loop.beginSyncCmd(name="s1") as s1:
            s1.at_usec(0)
            s1.fireAt(          # Coalesce
                loc             = (0.0, 0.0, 0.0),
                # loc             = "ppl_loop",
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
                # loc             = "ppl_loop",
                pressure        = P_TREAT,
                elements        = ELE_TREAT
            )
            # s2.at_sec(1.0/PRF_TREAT)
            s2.at_sec(max(0.0, 1.0/PRF_TREAT - N_BURST/PRF_BURST))
            # s2.at_sec( 1.0 / PRF_TREAT - N_BURST/PRF_BURST )

    t.executeCommand(name="ppl_loop", return_now=0)

def test_dataAcq(t: Transducer, n_pulses: int = N_CHAR) -> None:
    """Characterization point: n_pulses at one location, each recorded.

    Fires the same coalesce-burst + treat pair, with the same acquisition, as
    `volume_treatment`, so the damage fitted from this point is for the pulse
    the volume receives. Overwrites the uploaded steering table; `locs` must be
    re-uploaded (transducer_startup) before a volume treatment.

    :param t: transducer with the FPGAs connected
    :type t: Transducer

    :param n_pulses: pulses to fire and record at the point
    :type n_pulses: int

    :returns: nothing; one bulk save lands in SAVE_DIR after the loop
    :rtype: None
    """
    locs = np.zeros((n_pulses, 3))                  # (n_pulses, 3), mm
    t.uploadSteeringLocs(locs)

    with t.startLoop(name="ppl_loop", endVal=locs.shape[0]) as ppl_loop:
        with ppl_loop.beginSyncCmd(name="s1") as s1:
            s1.at_usec(0)
            s1.fireAt(          # Coalesce
                loc             = "ppl_loop",
                pressure        = P_BURST,
                burst_count     = N_BURST,
                burst_prf       = PRF_BURST,
                elements        = ELE_BURST
            )
            s1.at_sec( N_BURST/PRF_BURST )

        with ppl_loop.beginSyncCmd(name="s2") as s2:
            s2.at_usec(0)
            s2.fireAt(          # Treat
                loc             = "ppl_loop",
                pressure        = P_TREAT,
                elements        = ELE_TREAT
            )
            s2.beginDataAcq(
                duration_usec       = ACQ_DUR,
                sampling_freq       = ACQ_FREQ,
                transfer_data       = "after_loop",
                start_wrt_nuc       = -50e-6,
                match_firing_phase  = 2,
                gain                = ACQ_GAIN
            )
            s2.at_sec(max(0.0, 1.0 / PRF_TREAT - N_BURST/PRF_BURST ))

    t.executeCommand(name="ppl_loop", return_now=0)

def plan_dose(patient_id: str) -> int | None:
    """Fit the characterization points and turn the result into a PPL.

    Needs no hardware. Runs `damage_fit.characterize` on CHAR_FILES with the
    target on TARGET_SPRING, then `dose_plan.ppl_for_target` on the lattice of
    CLOUD and OVERLAP. Written to SAVE_DIR: the parameter table
    (<patient_id>_2spring_params.csv), the per-point lifespan fits
    (<patient_id>_ls.png), the damage curves (<patient_id>_dmgPred.png) and
    the printed report (plan.txt). An existing file is never overwritten; a
    `_<k>` suffix is added instead. The figures also stay open for the caller
    to show, including when the target is never reached.

    :param patient_id: prefix of the table and figure names
    :type patient_id: str

    :returns: PPL to enter in the PPL constant; None when the mean damage
        never reaches TARGET_DAMAGE
    :rtype: int | None
    """
    if NUC_SAMPLE is None or COLLAPSE_WINDOW is None or not CHAR_FILES:
        raise ValueError("set CHAR_FILES, NUC_SAMPLE and COLLAPSE_WINDOW first")

    report = io.StringIO()
    with redirect_stdout(_Tee(sys.stdout, report)):
        res = characterize(
            paths                   = CHAR_FILES,
            collapse_window_samples = COLLAPSE_WINDOW,
            nuc_sample              = NUC_SAMPLE,
            target_damage           = TARGET_DAMAGE,
            csv_path                = SAVE_DIR / f"{patient_id}_2spring_params.csv",
            spring                  = TARGET_SPRING,
            pulses                  = FIT_PULSES,
            seed                    = FIT_SEED,
        )
        if res.n_target < 0:
            print(f"  no PPL: mean damage never reaches {TARGET_DAMAGE}")
            ppl = None
        else:
            ppl = ppl_for_target(res.n_target, CLOUD, OVERLAP)

    fig_ls, fig_dmg = res.figures
    fig_ls.savefig(free_path(SAVE_DIR / f"{patient_id}_ls.png"), dpi=150)
    fig_dmg.savefig(free_path(SAVE_DIR / f"{patient_id}_dmgPred.png"), dpi=150)
    with open(free_path(SAVE_DIR / "plan.txt"), "x") as fh:
        fh.write(report.getvalue())
    return ppl

class _Tee(io.TextIOBase):
    """Text stream that writes to every stream it was given."""

    def __init__(self, *streams: io.TextIOBase) -> None:
        self.streams = streams

    def write(self, s: str) -> int:
        for stream in self.streams:
            stream.write(s)
        return len(s)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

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
    import glob
    import os
    fnames = glob.glob("liver_dose_2026/save_data/outdata*.npz")
    if len(fnames) > 0:
        for f in fnames:
            os.remove(f)

    md = TreatmentMetaData(
        patient_id="muscle_S2_99_6",
        loc_name="vol",
        project="dose_monitoring",
        technician_name="joseph",   
        treatment_type="ex_vivo",
        species="pig",
        target="muscle",
    )

    # hardware-free: fit CHAR_FILES and print the PPL, then stop
    # plan_dose(md.patient_id); plt.show(); raise SystemExit

    t = transducer_startup(saveH5=True, md=md)

    # plot_treatment_region(locs); plt.show()
    # LOC_FILE = SAVE_DIR / f"{md.patient_id}_loc{md.loc_id}.npy"
    # np.save(LOC_FILE, locs)
    # volume_treatment(t, locs, PPL)

    # pre_flight_query(t, locs)

    test_pressure(t)

    # test_dataAcq(t)


    


