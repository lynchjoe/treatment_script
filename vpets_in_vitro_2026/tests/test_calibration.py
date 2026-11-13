import json
import copy

import numpy as np
import pytest

from common import calibration as K


def test_fake_roundtrip(tmp_path, fake_cal):
    p = tmp_path / "c.json"
    K.save(fake_cal, str(p))
    assert K.load(str(p), allow_dry_run=True) == json.loads(p.read_text())
    with pytest.raises(FileExistsError):
        K.save(fake_cal, str(p))
    K.save(fake_cal, str(p), overwrite=True)


def test_refusals(tmp_path, fake_cal):
    with pytest.raises(K.CalibrationError, match="no calibration"):
        K.load(str(tmp_path / "missing.json"))
    p = tmp_path / "c.json"
    p.write_text(json.dumps(fake_cal))
    with pytest.raises(K.CalibrationError, match="dry_run"):
        K.load(str(p))
    p.write_text("{not json")
    with pytest.raises(K.CalibrationError, match="not JSON"):
        K.load(str(p))


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c["R_BA"][0].__setitem__(0, 0.9), "rotation|inconsistent"),
    (lambda c: c["array_origin_in_base_m"].__setitem__(0, c["array_origin_in_base_m"][0] + 1e-3), "inconsistent"),
    (lambda c: c["home_tcp_pose"].__setitem__(0, 0.0), "home_tcp_pose"),
    (lambda c: c["envelope"].pop("max_speed_m_s"), "envelope|malformed"),
    (lambda c: c["envelope"].__setitem__("max_speed_m_s", 0.2), "max_speed_m_s"),
    (lambda c: c["envelope"].__setitem__("max_rotation_rad", -1.0), "max_rotation_rad"),
    (lambda c: c.pop("robot_host"), "keys"),
    (lambda c: c["tcp_to_phantom_point"].__setitem__("translation_m", [0, 0, 0.3]), "inconsistent"),
])
def test_validate_inconsistent(fake_cal, mutate, match):
    c = copy.deepcopy(fake_cal)
    mutate(c)
    with pytest.raises(K.CalibrationError, match=match):
        K.validate(c)


def test_axes_from_taught_refuses_rotation_and_short_jogs(fake_cal):
    t = {k: np.array(v) for k, v in fake_cal["taught_tcp_poses"].items()}
    T_TP = np.eye(4)
    T_TP[:3, 3] = fake_cal["tcp_to_phantom_point"]["translation_m"]
    from common.geometry import R_to_rotvec, axis_angle_R, rotvec_to_R
    rot = t["axial"].copy()  # 2 deg about base z, which leaves the phantom point (on tool z) in place
    rot[3:] = R_to_rotvec(axis_angle_R([0, 0, 1], np.deg2rad(2)) @ rotvec_to_R(rot[3:]))
    with pytest.raises(K.CalibrationError, match="re-oriented"):
        K.axes_from_taught(t["home"], rot, t["lateral_x"], T_TP)
    with pytest.raises(K.CalibrationError, match="jog"):
        K.axes_from_taught(t["home"], t["home"] + np.r_[0, 0, 0.001, 0, 0, 0], t["lateral_x"], T_TP)
    with pytest.raises(K.CalibrationError, match="30 deg"):
        K.axes_from_taught(t["home"], t["axial"], t["axial"] + np.r_[0, 0, 0.001, 0, 0, 0], T_TP)


def test_axes_orthonormal_with_skewed_jogs(fake_cal):
    t = {k: np.array(v) for k, v in fake_cal["taught_tcp_poses"].items()}
    T_TP = np.eye(4)
    lat = t["lateral_x"].copy()
    lat[:3] += [0.002, -0.003, 0.0]  # not orthogonal to the axial jog
    R, o = K.axes_from_taught(t["home"], t["axial"], lat, T_TP)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.linalg.det(R) > 0
