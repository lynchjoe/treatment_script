"""breathing.py: the D10 path, its S2 no-variation form, and excursion_pose."""

import numpy as np
import pytest

import breathing as BR


def test_path_starts_and_ends_at_home():
    tr = BR.resp_trajectory(cycles=2)
    assert np.allclose(tr.p[0], 0) and np.allclose(tr.p[-1], 0)
    assert np.allclose(tr.R, np.eye(3))


def test_extents_within_scale_range():
    tr = BR.resp_trajectory(cycles=4)
    span = tr.p.max(0) - tr.p.min(0)                                       # (3,) m
    ext = np.asarray(BR.RESP_EXTENT_M)
    assert np.all(span <= ext * BR.RESP_AMP_SCALE_RANGE[1] + 1e-9)
    assert np.all(span >= ext * BR.RESP_AMP_SCALE_RANGE[0] - 1e-6)


def test_breath_scales_bounded_and_reproducible():
    a1, p1 = BR.resp_breath_scales(20, seed=3)
    a2, p2 = BR.resp_breath_scales(20, seed=3)
    a3, _ = BR.resp_breath_scales(20, seed=4)
    assert np.array_equal(a1, a2) and np.array_equal(p1, p2) and not np.array_equal(a1, a3)
    lo, hi = BR.RESP_AMP_SCALE_RANGE
    assert np.all((a1 >= lo) & (a1 <= hi))


def test_varied_path_is_flagged():
    assert BR.resp_trajectory(cycles=3).meta["breath_variation"] is True


def test_s2_path_has_identical_breaths():
    tr = BR.imaging_trajectory_no_variation(3)
    assert tr.meta["breath_variation"] is False
    b = tr.meta["breaths"]
    assert all(x["amp_scale"] == 1.0 and x["period_scale"] == 1.0 for x in b)
    assert len({round(x["period_s"], 9) for x in b}) == 1
    n = [x["i_end"] - x["i_start"] for x in b]
    assert len(set(n)) == 1


def test_s2_path_refuses_scale_ranges():
    with pytest.raises(ValueError):
        BR.imaging_trajectory_no_variation(2, amp_range=(0.9, 1.1))


def test_excursion_pose():
    p = BR.excursion_pose(np.array([np.nan, 0.0, 0.5, 1.0]))
    assert p.shape == (4, 3)
    assert np.allclose(p[[0, 1, 3]], 0, atol=1e-9)
    end_inhale = BR.resp_trajectory(cycles=1, amp_range=(1, 1), period_range=(1, 1)).meta["end_inhale_m"]
    assert np.allclose(p[2], end_inhale, atol=2e-4)
