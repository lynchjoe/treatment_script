"""The treatment cube and its steering partitions.

The cube is an HCP lattice of bubble-cloud centres from sukesChip's generator, as
liver_dose_2026/script.py builds its volume: point_spacing 1 with the anisotropy in ``xyzstretch``
(cloud x (1 - overlap)), shuffled with a fixed seed so the dose spreads over the cube. ``genPts``
clips to the prescribed box rather than filling it (a 10 mm cube spans about 8.7 mm), on purpose
in sukesChip (treatment_script CLAUDE.md 8). It does not mutate its arguments.

Partitions. Partition k is the cube shifted to target k, and the K partitions are uploaded as one
table of K x N rows (``uploadSteeringLocs``), then cut with ``setSteeringLocPartitionParams(K, N)``
(the backend checks the partitions against the rows uploaded, so this order). A loop-steered fire
reads row ``counter + k N`` (client program_execution_handler.h:1092, :1146): the resume's
``steerToPartition(k)`` moves only the offset, so location i is the same phantom point in every
partition and the per-location dose survives a switch. The location loop must have endVal == N
exactly; a longer loop reads into the next partition unchecked.

Upload happens after the capture and before the treatment command is built: the backend bounds
the fires' timing over all K partitions when the command is built and refuses a later partition
change outside it. sukesChip clears every board's partitions at connect, so a session never fires
from a table it did not upload itself. Arms ``none`` and ``gated`` fire only at home: their table
is the home partition alone, so the charge-time check covers exactly the rows that can fire.
"""

from dataclasses import dataclass

import numpy as np

MAX_PARTITIONS = 255                              # steerToPartition rides a u8


def cube_locs(cube_mm: tuple, cloud_mm: tuple, overlap: float, seed: int) -> np.ndarray:
    """The cube's cloud centres about 0, in firing order.

    :param cube_mm: prescribed cube, (3,) mm
    :type cube_mm: tuple
    :param cloud_mm: bubble cloud x / y / z size, (3,) mm
    :type cloud_mm: tuple
    :param overlap: fraction of a cloud shared with each neighbour
    :type overlap: float
    :param seed: shuffle seed
    :type seed: int
    :returns: (N, 3) m
    :rtype: ndarray
    """
    from histotripsy.utils.geometry.steering import HCP
    cloud = np.array(cloud_mm, float)
    pts = HCP().genPts(point_spacing=1.0, xyzstretch=cloud * (1.0 - overlap), steering_dims=np.array(cube_mm, float),
                       origin=np.zeros(3), bubble_radii=cloud / 2.0, shape="cube", random_order=True, rng_seed=seed)
    return np.asarray(pts, float) * 1e-3                                                   # (N, 3) m


@dataclass(frozen=True)
class Layout:
    """What goes onto the array.

    :ivar locs_m: the table, (K x N, 3) m; rows k N .. k N + N - 1 are partition k
    :ivar n_locs: N, locations per partition
    :ivar K: partitions
    :ivar targets_m: partition centres, (K, 3) m
    """
    locs_m: np.ndarray
    n_locs: int
    K: int
    targets_m: np.ndarray

    def describe(self) -> dict:
        """:returns: JSON-able summary for the run file
        :rtype: dict
        """
        return {"n_locs": int(self.n_locs), "K": int(self.K), "n_rows": int(len(self.locs_m)),
                "targets_mm": (self.targets_m * 1e3).tolist(),
                "reach_mm": float(np.linalg.norm(self.locs_m, axis=1).max() * 1e3)}


def partition_layout(targets_m: np.ndarray, cube_m: np.ndarray, max_steer_mm: float) -> Layout:
    """Partition k = cube + targets_m[k].

    :param targets_m: partition centres in slot order, (K, 3) m
    :type targets_m: ndarray
    :param cube_m: cube_locs(), (N, 3) m
    :type cube_m: ndarray
    :param max_steer_mm: no row farther than this from the focus
    :type max_steer_mm: float, mm
    :returns: layout
    :rtype: Layout
    """
    tg = np.array(targets_m, float).reshape(-1, 3)                                         # (K, 3) m
    cube = np.asarray(cube_m, float)                                                       # (N, 3) m
    if not np.isfinite(tg).all() or not 1 <= len(tg) <= MAX_PARTITIONS:
        raise ValueError(f"targets must be finite, 1..{MAX_PARTITIONS} of them")
    locs = (tg[:, None, :] + cube[None]).reshape(-1, 3)                                    # (K N, 3) m
    reach_mm = float(np.linalg.norm(locs, axis=1).max() * 1e3)
    if reach_mm > max_steer_mm:
        raise ValueError(f"a treatment location is {reach_mm:.1f} mm from the focus > MAX_STEER_MM {max_steer_mm:g}")
    return Layout(locs, len(cube), len(tg), tg)


def upload(t, lay: Layout) -> None:
    """Table, then the partitions, in mm. Nothing may be executing. Refused on a sukesChip without
    the partition path (``nSteeringPartitions`` set at connect).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param lay: layout
    :type lay: Layout
    """
    n = getattr(t, "nSteeringPartitions", None)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise RuntimeError("the imported sukesChip has no steering partitions (nSteeringPartitions); nothing was sent")
    t.uploadSteeringLocs(np.asarray(lay.locs_m, float) * 1e3, units="mm")
    t.setSteeringLocPartitionParams(num_partitions=int(lay.K), locs_per_partition=int(lay.n_locs), mem_idx0=0,
                                    active_part=0)
