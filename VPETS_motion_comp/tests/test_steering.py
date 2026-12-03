"""steering.py: the 1 cm cube and the two layouts (I4)."""

import numpy as np
import pytest

import steering


class RecordingTransducer:
    def __init__(self, partition_api=True):
        self.calls = []
        if partition_api:
            self.nSteeringPartitions = 1                            # the partition branch's marker after connect

    def uploadSteeringLocs(self, sl, units="mm"):
        self.calls.append(("uploadSteeringLocs", np.array(sl), units))

    def setSteeringLocPartitionParams(self, num_partitions=0, locs_per_partition=0, mem_idx0=0, active_part=0):
        self.calls.append(("setSteeringLocPartitionParams", num_partitions, locs_per_partition, mem_idx0, active_part))


@pytest.fixture(scope="module")
def cube():
    return steering.cube_locs()


TARGETS = np.array([[0.0, 0.0, 0.0], [0.001, 0.004, -0.001], [0.002, 0.008, -0.002]])    # (3, 3) m


def test_cube_in_metres_inside_prescription(cube):
    assert cube.ndim == 2 and cube.shape[1] == 3 and len(cube) > 10
    half = steering.CUBE_MM / 2 * 1e-3
    assert np.all(np.abs(cube) <= half + 1e-9)
    assert np.abs(cube).max() > 0.3 * half.max()                   # metres, not mm or um
    assert np.allclose(steering.cube_locs(), cube)                 # seeded order


def test_partition_layout_order(cube):
    lay = steering.layout("partition", TARGETS, TARGETS[0], cube)
    N = len(cube)
    assert lay.n_locs == N and lay.K == 3 and lay.locs_m.shape == (3 * N, 3)
    for k in range(3):
        assert np.allclose(lay.locs_m[k * N:(k + 1) * N], cube + TARGETS[k])
    assert lay.steer_for(2) == {"partition": 2}


def test_offset_layout(cube):
    home = TARGETS[0] + 0.0005
    lay = steering.layout("offset", TARGETS, home, cube)
    assert np.allclose(lay.locs_m, cube + home)
    assert np.allclose(lay.offsets_mm, (TARGETS - home) * 1e3)
    assert np.allclose(lay.steer_for(1)["offset_mm"], (TARGETS[1] - home) * 1e3)


def test_no_mutation(cube):
    tg, c = TARGETS.copy(), cube.copy()
    steering.layout("partition", tg, tg[0], c)
    steering.layout("offset", tg, tg[0], c)
    assert np.array_equal(tg, TARGETS) and np.array_equal(c, cube)


def test_refusals(cube):
    with pytest.raises(ValueError):
        steering.layout("partition", np.vstack([TARGETS, [np.nan] * 3]), TARGETS[0], cube)
    with pytest.raises(ValueError):
        steering.layout("partition", np.zeros((256, 3)), np.zeros(3), cube)
    with pytest.raises(ValueError):
        steering.layout("offset", np.array([[0, 0, 0], [0.03, 0, 0]]), np.zeros(3), cube)
    with pytest.raises(ValueError):
        steering.layout("other", TARGETS, TARGETS[0], cube)
    lay = steering.layout("partition", TARGETS, TARGETS[0], cube)
    with pytest.raises(ValueError):
        lay.steer_for(3)


def test_upload_partition_rows_before_params(cube):
    t = RecordingTransducer()
    lay = steering.layout("partition", TARGETS, TARGETS[0], cube)
    steering.upload(t, lay)
    assert [c[0] for c in t.calls] == ["uploadSteeringLocs", "setSteeringLocPartitionParams"]
    _, sl, units = t.calls[0]
    assert units == "mm" and np.allclose(sl, lay.locs_m * 1e3) and len(sl) == 3 * len(cube)
    assert t.calls[1][1:] == (3, len(cube), 0, 0)


def test_upload_offset_clears_partitions_first(cube):
    t = RecordingTransducer(partition_api=False)
    steering.upload(t, steering.layout("offset", TARGETS, TARGETS[0], cube))
    assert [c[0] for c in t.calls] == ["setSteeringLocPartitionParams", "uploadSteeringLocs"]
    assert t.calls[0][1:] == (0, 0, 0, 0) and len(t.calls[1][1]) == len(cube)


def test_partition_refused_without_partition_api(cube):
    t = RecordingTransducer(partition_api=False)
    with pytest.raises(steering.PartitionAPIMissing):
        steering.upload(t, steering.layout("partition", TARGETS, TARGETS[0], cube))
    assert t.calls == []
