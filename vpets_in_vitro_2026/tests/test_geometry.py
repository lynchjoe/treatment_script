import numpy as np
import pytest

from common import arm_io, geometry as G


def test_rotvec_roundtrip_near_pi():
    rv = np.array([[np.pi, 0, 0], [0, 0, 1e-12], [0.3, -0.2, 0.1], [np.pi - 1e-7, 1e-4, 0]])
    R = G.rotvec_to_R(rv)
    R2 = G.rotvec_to_R(G.R_to_rotvec(R))
    assert np.allclose(R, R2, atol=1e-9)
    assert np.allclose(G.rot_angle(R), np.linalg.norm(rv, axis=1), atol=1e-6)


def test_pose_T_inverse():
    pose = np.array([0.4, -0.3, 0.5, np.pi, 0.01, -0.02])
    T = G.pose_to_T(pose)
    assert np.allclose(T @ G.T_inv(T), np.eye(4), atol=1e-12)
    assert np.allclose(G.pose_to_T(G.T_to_pose(T)), T, atol=1e-12)


def test_frames_roundtrip_and_home(frames):
    p0, R0 = frames.array_from_tcp(frames.home_tcp)
    assert np.linalg.norm(p0) < 1e-12 and G.rot_angle(R0) < 1e-9
    rng = np.random.default_rng(1)
    p = rng.normal(0, 0.01, (20, 3))
    R = G.rotvec_to_R(rng.normal(0, 0.05, (20, 3)))
    tcp = frames.tcp_from_array(p, R)
    p2, R2 = frames.array_from_tcp(tcp)
    assert np.allclose(p, p2, atol=1e-12) and np.allclose(R, R2, atol=1e-12)


def test_fake_calibration_axes(frames):
    # A z = base -y, A x = base +z (calibration.fake_calibration)
    assert np.allclose(frames.R_BA[:, 2], [0, -1, 0], atol=1e-9)
    assert np.allclose(frames.R_BA[:, 0], [0, 0, 1], atol=1e-9)


def test_pivot_keeps_phantom_point_fixed_in_base(frames):
    tr = G.pivot(angle_rad=np.deg2rad(2.0), hold_s=0.1)
    assert np.abs(tr.p).max() < 1e-12
    tcp = frames.tcp_from_array(tr.p, tr.R)
    pp_base = frames.tcp_to_pp(tcp)[:, :3, 3]
    assert np.abs(pp_base - frames.p_BA).max() < 1e-9
    # but the installed TCP swings by ~L * theta
    swing = np.linalg.norm(tcp[:, :3] - frames.home_tcp[:3], axis=1).max()
    L = np.linalg.norm(frames.T_TP[:3, 3])
    assert swing == pytest.approx(L * np.deg2rad(2.0), rel=0.05)


def test_rotate_about_point_moves_distant_points():
    Rd = G.axis_angle_R([0, 0, 1], np.deg2rad(3))
    p, R = G.rotate_about_point(np.zeros(3), np.eye(3), Rd, np.zeros(3))
    near, far = np.array([0.001, 0, 0]), np.array([0.05, 0, 0])
    assert np.linalg.norm(R @ near + p - near) < 1e-4
    assert np.linalg.norm(R @ far + p - far) > 2e-3


def test_smooth_ramp_limits():
    dt = 1 / 125
    s = G.smooth_ramp(0.0225, 0.025, 0.1, dt)
    v = np.diff(s) / dt
    a = np.diff(s, 2) / dt**2
    assert s[0] == 0 and s[-1] == 0.0225
    assert v.max() <= 0.025 * 1.001 and a.max() <= 0.1 * 1.05
    short = G.smooth_ramp(-1e-4, 0.025, 0.1, dt)
    assert short[-1] == -1e-4 and np.all(np.diff(short) <= 0)


@pytest.mark.parametrize("make", [
    lambda: G.excursion((0, 0, 1), repeats=2, hold_s=0.5),
    lambda: G.excursion((1, 0, 0), repeats=1, hold_s=0.5),
    lambda: G.rotation_excursion(repeats=1, hold_s=0.5),
    lambda: G.staircase((0, 0, 1), hold_s=0.3),
    lambda: G.tilted_ellipse((0.2, 0, 1), (1, 0, 0), n_cycles=2),
    lambda: G.pivot(hold_s=0.3),
])
def test_generators_valid_and_home(make, frames, envelope):
    tr = make()
    assert np.linalg.norm(tr.p[0]) < 1e-12 and np.linalg.norm(tr.p[-1]) < 1e-12
    assert G.rot_angle(tr.R[-1]) < 1e-9
    G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())


def test_ellipse_dwell_and_amplitude():
    tr = G.tilted_ellipse((0, 0, 1), (1, 0, 0), a_m=0.0075, b_m=0.0025, period_s=4.0, dwell_frac=0.4, n_cycles=3)
    at_home = np.linalg.norm(tr.p, axis=1) < 1e-9
    assert at_home.mean() > 0.38
    assert tr.p[:, 2].max() == pytest.approx(0.015, rel=1e-3)
    assert tr.duration_s == pytest.approx(3 * 4.0 + 0.4 * 4.0, abs=0.05)


def test_validate_rejects(frames, envelope):
    lim = arm_io.default_limits()
    with pytest.raises(G.EnvelopeError, match="p.z"):
        G.validate_trajectory(G.excursion((0, 0, 1), dist_m=0.04, repeats=1), frames, envelope, lim)
    with pytest.raises(G.EnvelopeError, match="speed"):
        G.validate_trajectory(G.excursion((0, 0, 1), dist_m=0.02, speed_m_s=0.045, accel_m_s2=0.1, repeats=1),
                              frames, envelope, lim)
    with pytest.raises(G.EnvelopeError, match="rotation"):
        G.validate_trajectory(G.rotation_excursion(angle_rad=np.deg2rad(10), repeats=1), frames, envelope, lim)
    mv = G.move_linear(np.zeros(3), np.eye(3), np.array([0, 0, 0.005]), 0.01, 0.1)
    with pytest.raises(G.EnvelopeError, match="rest"):
        G.validate_trajectory(mv, frames, envelope, lim)
    tr = G.excursion((0, 0, 1), repeats=1, hold_s=0.2)
    far = frames.home_tcp.copy()
    far[0] += 0.003
    with pytest.raises(G.EnvelopeError, match="first pose"):
        G.validate_trajectory(tr, frames, envelope, lim, current_tcp=far)
    G.validate_trajectory(tr, frames, envelope, lim, current_tcp=frames.home_tcp)
    bad = G.Trajectory(tr.p.copy(), tr.R.copy(), tr.mark)
    bad.p[len(bad) // 2] = np.nan
    with pytest.raises(G.EnvelopeError, match="finite"):
        G.validate_trajectory(bad, frames, envelope, lim)


def test_validate_tcp_step_limit(frames, envelope):
    # a pivot that the phantom-point envelope allows but whose TCP swing breaks a tight ServoLimits step
    from armctl import ServoLimits
    tr = G.pivot(angle_rad=np.deg2rad(3), w_max=np.deg2rad(5), hold_s=0.2)
    tight = ServoLimits(max_speed_mps=0.005)
    with pytest.raises(G.EnvelopeError, match="TCP step"):
        G.validate_trajectory(tr, frames, envelope, tight)


def test_fence(frames, envelope):
    fence = G.RuntimeFence(frames, envelope)
    ok = frames.tcp_from_array(np.array([0, 0, 0.01]), np.eye(3))
    fence.check_target(ok)
    fence.check_measured(ok, ok)
    out = frames.tcp_from_array(np.array([0, 0, 0.026]), np.eye(3))
    with pytest.raises(G.FenceViolation):
        fence.check_target(out)
    fence.check_measured(out)  # within the 4 mm measured-pose margin
    way_out = frames.tcp_from_array(np.array([0, 0, 0.031]), np.eye(3))
    with pytest.raises(G.FenceViolation):
        fence.check_measured(way_out)
    lagging = frames.tcp_from_array(np.array([0, 0, 0.004]), np.eye(3))
    with pytest.raises(G.FenceViolation, match="tracking"):
        fence.check_measured(lagging, frames.tcp_from_array(np.array([0, 0, 0.0105]), np.eye(3)))
    tilted = frames.tcp_from_array(np.zeros(3), G.axis_angle_R([1, 0, 0], np.deg2rad(7.5)))
    with pytest.raises(G.FenceViolation, match="rotation"):
        fence.check_measured(tilted)
