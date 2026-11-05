"""Pulses per steering location (PPL) for an HCP volume treatment.

One sweep of the lattice puts one cloud on every origin. Averaged over a
primitive unit cell (gaps included), that sweep leaves each voxel with
`mean_overlap` pulses: voxel hit count / voxel count. PPL is the number of
sweeps that brings this cell average up to a target per-location pulse count.

The geometry is `HCP().genPts(point_spacing=1, xyzstretch=CLOUD*(1-OVERLAP))`
from sukesChip: an ideal HCP lattice (unit nearest-neighbour distance, close-
packed planes in xy, stacking along z) scaled per axis by the stretch. An axis
scaling leaves every voxel's cloud count unchanged, so the cell average is
computed on the unscaled lattice with the cloud radii divided by the stretch,
which is what doseDelivery's periodic-cell function accepts.

This is a bulk-lattice average. It ignores the cube's faces, where clouds have
fewer neighbours, and it is a mean of pulse counts, not of damage: voxels near
a cloud centre are covered by that cloud alone and receive about PPL pulses,
not PPL * mean_overlap.
"""

from __future__ import annotations

import math

import numpy as np

from src.electronic_steering import get_periodic_electronic_steering_cev

CELL_RES    = 100       # samples per lattice vector in the unit cell


def mean_overlap(cloud_mm: np.ndarray, overlap: float, res: int = CELL_RES) -> float:
    """Unit-cell average of the clouds covering a voxel, for one pulse per origin.

    Also checked against the closed form V_cloud / V_cell-per-origin, which
    holds for any periodic packing; a mismatch over 1% raises.

    :param cloud_mm: full xyz extent of the bubble cloud, in mm
    :type cloud_mm: np.ndarray with shape (3,)

    :param overlap: fraction of the cloud shared with each neighbour, as in
        the treatment script's OVERLAP
    :type overlap: float

    :param res: samples per lattice vector; res**3 samples in the cell
    :type res: int

    :returns: mean pulses per voxel delivered by one sweep
    :rtype: float
    """
    stretch_mm = np.asarray(cloud_mm, dtype=float) * (1.0 - overlap)    # (3,), genPts xyzstretch
    cloud_r = 0.5 * np.asarray(cloud_mm, dtype=float) / stretch_mm      # (3,), unscaled lattice units

    sampled = get_periodic_electronic_steering_cev(cloud_r, "HCP", 1.0, 1, res)

    # ideal HCP with unit spacing holds one origin per 1/sqrt(2) of volume
    closed = (4.0 / 3.0) * math.pi * np.prod(cloud_r) * math.sqrt(2.0)
    if abs(sampled - closed) > 0.01 * closed:
        raise RuntimeError(f"unit-cell overlap {sampled:.4f} disagrees with the "
                           f"closed form {closed:.4f}; raise `res`")
    return float(sampled)


def ppl_for_target(n_target: int, cloud_mm: np.ndarray, overlap: float,
                   res: int = CELL_RES) -> int:
    """Sweeps of the lattice that bring the unit-cell average to `n_target` pulses.

    Rounded up, so the cell average never falls short of the target.

    :param n_target: pulses a single location needs, from the damage fit
    :type n_target: int

    :param cloud_mm: full xyz extent of the bubble cloud, in mm
    :type cloud_mm: np.ndarray with shape (3,)

    :param overlap: fraction of the cloud shared with each neighbour
    :type overlap: float

    :param res: samples per lattice vector in the unit cell
    :type res: int

    :returns: PPL to enter in the treatment script
    :rtype: int
    """
    per_sweep = mean_overlap(cloud_mm, overlap, res)
    ppl = math.ceil(n_target / per_sweep)

    print(f"=== DOSE PLAN: HCP, cloud {np.round(cloud_mm, 3).tolist()} mm, overlap {overlap:g} ===")
    print(f"  mean overlap per sweep : {per_sweep:.4f} pulses/voxel (unit-cell average)")
    print(f"  target pulses          : {n_target}")
    print(f"  PPL = ceil({n_target} / {per_sweep:.4f}) = {ppl}"
          f"   -> cell average {ppl * per_sweep:.1f} pulses")
    return ppl
