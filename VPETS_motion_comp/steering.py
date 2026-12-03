"""S5 steering (DESIGN.md I4): the treatment cube and its two layouts on the array.

The cube is a 1 cm HCP cloud lattice from sukesChip's generator, as ``liver_dose_2026/script.py``
builds its volume (point_spacing 1 with the anisotropy in ``xyzstretch``, so the lattice divided by
PITCH_MM is a plain HCP). ``genPts`` clips to the prescribed box rather than filling it: the block
is centred on its own extent and loses a partial outer layer, so a 10 mm prescription spans a little
less than +-5 mm (treatment_script CLAUDE.md 8; deliberate in sukesChip, not corrected here).
It does not mutate its arguments (same section); copies are passed anyway.

Two layouts, built side by side and chosen on the bench (DESIGN.md S5):

- "partition" (a): K partitions of N locations, partition k = cube + target_A_m[k], concatenated in
  slot order so partition index == reference slot. Uploaded as ``uploadSteeringLocs`` of all K x N
  rows, then ``setSteeringLocPartitionParams(num_partitions=K, locs_per_partition=N, mem_idx0=0,
  active_part=0)`` (the backend refuses partitions spanning more rows than were uploaded); the
  resume switches with ``feedback.steerToPartition(k)``. A fire reads row
  ``loop counter + mem_idx0 + k*N`` (client program_execution_handler.h:1092, :1146): the switch
  moves only the offset, and the steering loop must have endVal == N exactly, since a longer loop
  silently reads into the next partition. Aberration-correction delays and ctfromlistidx are not
  partition-offset. Needs sukesChip's partition path (branch vpets-motion-partitions; DESIGN.md 8).
- "offset" (b): one cube at the home target; the resume carries the ABSOLUTE offset
  target_A_m[k] - home (``feedback.offsetSteering``, mm), applied only to fires built with
  ``fireAt(live_offset=True)`` (SC utils/plotting/feedback.py:144-166).

Location i is the same phantom point in every partition and under every offset, so per-location
dose counts survive a switch. Lengths are metres except where a name says ``_mm``; the array gets mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---- the treatment cube (PLACEHOLDER lattice: liver_dose_2026's cloud and overlap) -----------------
CUBE_MM         = np.array([10.0, 10.0, 10.0])      # mm, prescribed treatment cube (DESIGN.md 1: 1 cm)
CLOUD_MM        = np.array([2.0, 2.0, 4.0])         # mm, bubble cloud x / y / z size, PLACEHOLDER
OVERLAP         = 0.33                              # of the cloud, shared with each neighbour, PLACEHOLDER
PITCH_MM        = CLOUD_MM * (1.0 - OVERLAP)        # mm, HCP lattice stretch (1.34, 1.34, 2.68), PLACEHOLDER
RANDOM_ORDER    = True                              # fire the locations in shuffled order (dose spread over the cube)
SEED            = 42                                # shuffle seed, reproducible

# ---- layout limits ---------------------------------------------------------------------------
MAX_STEER_M     = 0.025                             # m, no uploaded location farther than this from the focus, PLACEHOLDER
MAX_PARTITIONS  = 255                               # steerToPartition's wire field is a u8 (SC utils/plotting/feedback.py:135)
VARIANTS        = ("partition", "offset")


def cube_locs() -> np.ndarray:
    """The treatment cube's locations, centred on 0 (I4), in firing order.

    :returns: locations, (N, 3) m
    :rtype: ndarray
    """
    from histotripsy.utils.geometry.steering import HCP
    pts = HCP().genPts(
        point_spacing   = 1.0,
        xyzstretch      = np.array(PITCH_MM, float),
        steering_dims   = np.array(CUBE_MM, float),
        origin          = np.zeros(3),
        bubble_radii    = np.array(CLOUD_MM, float) / 2.0,
        shape           = "cube",
        random_order    = RANDOM_ORDER,
        rng_seed        = SEED,
    )
    return np.asarray(pts, float) * 1e-3                      # (N, 3) m


@dataclass(frozen=True)
class Layout:
    """What goes onto the array for one variant.

    :ivar variant: "partition" or "offset"
    :ivar locs_m: the uploaded table, (K * N, 3) or (N, 3) m
    :ivar n_locs: N, locations per partition (the loop over the cube)
    :ivar K: references (= partitions for "partition")
    :ivar offsets_mm: (K, 3) mm offset sent for slot k ("offset"); None for "partition"
    :ivar home_A_m: (3,) m, the home target
    """
    variant: str
    locs_m: np.ndarray
    n_locs: int
    K: int
    offsets_mm: np.ndarray | None
    home_A_m: np.ndarray

    def steer_for(self, slot: int) -> dict:
        """The resume's steering for reference slot ``slot``.

        :param slot: reference slot, 0..K-1
        :type slot: int
        :returns: {"partition": int} or {"offset_mm": (3,) tuple}
        :rtype: dict
        """
        if not 0 <= slot < self.K:
            raise ValueError(f"slot {slot} outside 0..{self.K - 1}")
        if self.variant == "partition":
            return {"partition": int(slot)}
        return {"offset_mm": tuple(float(v) for v in self.offsets_mm[slot])}


def _targets(target_A_m: np.ndarray) -> np.ndarray:
    tg = np.array(target_A_m, float)                          # (K, 3) m, copy
    if tg.ndim != 2 or tg.shape[1] != 3 or len(tg) < 1:
        raise ValueError(f"target_A_m must be (K, 3), got {tg.shape}")
    if not np.all(np.isfinite(tg)):
        raise ValueError("target_A_m has NaN (I3 written without a targets file?): no steering without targets")
    return tg


def partition_locs(target_A_m: np.ndarray, cube_m: np.ndarray | None = None) -> np.ndarray:
    """Variant (a): partition k = cube + target_A_m[k], concatenated in slot order.

    :param target_A_m: reference targets, (K, 3) m (I3)
    :type target_A_m: ndarray
    :param cube_m: cube_locs() (computed if None), (N, 3) m
    :type cube_m: ndarray or None
    :returns: (K * N, 3) m; rows k * N .. k * N + N - 1 are partition k
    :rtype: ndarray
    """
    tg = _targets(target_A_m)
    cube = cube_locs() if cube_m is None else np.asarray(cube_m, float)
    return (tg[:, None, :] + cube[None, :, :]).reshape(-1, 3)


def offset_locs(home_A_m: np.ndarray, cube_m: np.ndarray | None = None) -> np.ndarray:
    """Variant (b): the cube at the home target, uploaded once.

    :param home_A_m: home target, (3,) m
    :type home_A_m: ndarray
    :param cube_m: cube_locs() (computed if None), (N, 3) m
    :type cube_m: ndarray or None
    :returns: (N, 3) m
    :rtype: ndarray
    """
    home = _targets(np.asarray(home_A_m, float)[None])[0]
    cube = cube_locs() if cube_m is None else np.asarray(cube_m, float)
    return cube + home[None]


def offsets_mm(target_A_m: np.ndarray, home_A_m: np.ndarray) -> np.ndarray:
    """Variant (b): the absolute live offset for slot k, target_A_m[k] - home.

    :param target_A_m: reference targets, (K, 3) m
    :type target_A_m: ndarray
    :param home_A_m: home target, (3,) m
    :type home_A_m: ndarray
    :returns: (K, 3) mm
    :rtype: ndarray
    """
    return (_targets(target_A_m) - np.asarray(home_A_m, float)[None]) * 1e3


def layout(variant: str, target_A_m: np.ndarray, home_A_m: np.ndarray, cube_m: np.ndarray | None = None) -> Layout:
    """Build one variant's layout and refuse what the array cannot take.

    :param variant: "partition" or "offset"
    :type variant: str
    :param target_A_m: reference targets in slot order, (K, 3) m; slot 0 = rest
    :type target_A_m: ndarray
    :param home_A_m: home target, (3,) m
    :type home_A_m: ndarray
    :param cube_m: cube_locs() (computed if None), (N, 3) m
    :type cube_m: ndarray or None
    :returns: layout
    :rtype: Layout
    :raises ValueError: unknown variant, NaN targets, too many partitions, a location past MAX_STEER_M
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} not in {VARIANTS}")
    tg = _targets(target_A_m)
    home = np.array(home_A_m, float)                          # (3,) m
    cube = cube_locs() if cube_m is None else np.asarray(cube_m, float)
    K, N = len(tg), len(cube)
    if variant == "partition":
        if K > MAX_PARTITIONS:
            raise ValueError(f"{K} partitions > {MAX_PARTITIONS} (u8 on the resume)")
        locs, offs = partition_locs(tg, cube), None
    else:
        locs, offs = offset_locs(home, cube), offsets_mm(tg, home)
    reach = np.linalg.norm(locs, axis=1).max() if offs is None else \
        np.linalg.norm(locs[None] + offs[:, None] * 1e-3, axis=2).max()
    if reach > MAX_STEER_M:
        raise ValueError(f"a treatment location is {reach * 1e3:.1f} mm from the focus > MAX_STEER_M "
                         f"{MAX_STEER_M * 1e3:.0f} mm")
    return Layout(variant, locs, N, K, offs, home)


class PartitionAPIMissing(RuntimeError):
    """The imported sukesChip has no partition support (no ``nSteeringPartitions`` after connect)."""


def require_partition_api(t) -> None:
    """Refuse variant "partition" on a Transducer without the partition fixes.

    Marker: ``t.nSteeringPartitions`` is an int >= 1 on a connected Transducer. The partition branch
    declares it in ``Transducer.__init__`` and sets it to 1 at connect, after the backend has
    cleared the partitions on every board (sukesChip-partitions server/arrayServer.py:386, :1370);
    sukesChip main (what the venv imports as of 2026-12-03) has no such attribute. Without the
    branch the build-time max_t_nuc and slot-gap checks cover partition 0 only, so partitions
    1..K-1 could be fired with unchecked timing. The marker is host-side: it cannot show what the
    boards' client runs, which the branch's connect-time clear needs (check the deployed client
    before trusting it).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :raises PartitionAPIMissing: no partition support
    """
    n = getattr(t, "nSteeringPartitions", None)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise PartitionAPIMissing("variant 'partition' needs sukesChip's partition branch (vpets-motion-partitions): "
                                  "the imported Transducer has no nSteeringPartitions after connect. Nothing was sent.")


def upload(t, lay: Layout) -> None:
    """Put a layout on the array. Variant "partition": ``uploadSteeringLocs`` of all K x N rows,
    then ``setSteeringLocPartitionParams`` (the backend checks the partitions against the rows
    uploaded, so this order is required); "offset": ``uploadSteeringLocs`` of the one cube. Both in
    mm. Nothing may be executing (uploadSteeringLocs refuses while running). Must run BEFORE any
    command that steers from these rows is built: the backend bounds the fires' timing over all K
    partitions at build time, refuses a later setSteeringLocPartitionParams that moves outside the
    offsets they were built under, and refuses a loop-steered fireAt whose loop endVal exceeds
    locs_per_partition. array_io.TransducerSource.prepare calls this right before
    mref.build_treat_program; no program built earlier in a session steers from a loop. Variant
    "offset" first clears any partitions (no-argument call; sukesChip also clears at connect, this
    is the second guard) and never partitions after. Variant "partition" is refused unless the
    partition API is present (require_partition_api).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param lay: layout
    :type lay: Layout
    :rtype: None
    """
    if lay.variant == "partition":
        require_partition_api(t)
    else:
        t.setSteeringLocPartitionParams()
    t.uploadSteeringLocs(np.asarray(lay.locs_m, float) * 1e3, units="mm")
    if lay.variant == "partition":
        t.setSteeringLocPartitionParams(num_partitions=int(lay.K), locs_per_partition=int(lay.n_locs),
                                        mem_idx0=0, active_part=0)


def describe(lay: Layout) -> dict:
    """:param lay: layout
    :type lay: Layout
    :returns: JSON-able summary (for the run file)
    :rtype: dict
    """
    return {"variant": lay.variant, "n_locs": int(lay.n_locs), "K": int(lay.K), "n_uploaded": int(len(lay.locs_m)),
            "home_A_m": np.asarray(lay.home_A_m).tolist(),
            "offsets_mm": None if lay.offsets_mm is None else np.asarray(lay.offsets_mm).tolist(),
            "cube_mm": CUBE_MM.tolist(), "cloud_mm": CLOUD_MM.tolist(), "overlap": OVERLAP,
            "pitch_mm": np.asarray(PITCH_MM).tolist(), "random_order": RANDOM_ORDER, "seed": SEED,
            "max_steer_m": MAX_STEER_M}
