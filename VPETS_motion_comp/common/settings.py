"""Settings overrides from run_vpets.py: one mechanism for every script.

The master writes the settings in force to a JSON file and passes its path in the environment
variable ``VPETS_SETTINGS``. Each consuming module calls, once, right after its own constants::

    from common import settings
    settings.apply(globals(), "exp1_motion_regimes")

which overwrites the module's constants listed for it in REGISTRY. Unknown keys, wrong types
and out-of-range values raise SettingsError (never a warning). Without the variable, nothing
changes: a script run directly keeps its in-file defaults. Hard safety caps (config.HARD_MAX_*,
ct limits, board facts) are not in REGISTRY and cannot be overridden.

JSON: {"schema": SCHEMA, "settings": {NAME: value}}; NAME is the master's name (REGISTRY key).
"""

from __future__ import annotations

import json
import os

import numpy as np

ENV_VAR = "VPETS_SETTINGS"
SCHEMA = "vpets_in_vitro_2026/settings/1"


class SettingsError(ValueError):
    """A settings file is malformed, names an unknown setting, or a value is out of range."""


def _caps():
    from . import config as C           # loaded before any consumer applies settings
    return C


# NAME -> (module key, attribute, kind, range check or None, comment)
# kinds: float, int, bool, str, floats (tuple of float), path, opt_float (None or float), choice:a|b
REGISTRY: dict = {
    # ---- acquisition (common.config) ----
    "RX_START_S":          ("common.config", "RX_START_S", "float", lambda v: 0 <= v <= 1e-3, "s, receive start after the fire"),
    "RX_DURATION_S":       ("common.config", "RX_DURATION_S", "float", lambda v: 0 < v <= 6e-3, "s, receive length"),
    "RX_FS_HZ":            ("common.config", "RX_FS_HZ", "float", lambda v: v > 0 and abs(50e6 / v - round(50e6 / v)) < 1e-9, "Hz, 50 MHz / integer"),
    "INTERROG_CT_S":       ("common.config", "INTERROG_CT_S", "float", lambda v: 120e-9 <= v < _caps().CT_PERMISSION_S, "s, interrogation charge time"),
    "INTERROG_GAIN_DB":    ("common.config", "INTERROG_GAIN_DB", "float", lambda v: -5.0 <= v <= 31.875, "dB, ADC gain"),
    "RAW_FAST_HZ":         ("common.config", "RAW_FAST_HZ", "float", lambda v: 1.0 <= v <= 100.0, "Hz, raw-mode high rate"),
    "LIVE_PRFS_HZ":        ("common.config", "LIVE_PRFS_HZ", "floats", lambda v: all(1.0 <= x <= 200.0 for x in v), "Hz, live rates"),
    "LIVE_REF_RULE":       ("common.config", "LIVE_REF_RULE", "choice:medoid|home_medoid", None, "live reference rule"),
    "LIVE_HOME_TOL_M":     ("common.config", "LIVE_HOME_TOL_M", "float", lambda v: 0 < v <= 5e-3, "m, home_medoid tolerance"),
    "LIVE_HOME_TOL_RAD":   ("common.config", "LIVE_HOME_TOL_RAD", "float", lambda v: 0 < v <= np.deg2rad(5), "rad"),
    "BOARD_FILL_FRACTION": ("common.config", "BOARD_FILL_FRACTION", "float", lambda v: 0 < v <= 0.9, "of the 64 MiB partition"),
    "START_LATENCY_S":     ("common.config", "START_LATENCY_S", "float", lambda v: -0.1 <= v <= 0.1, "s, assumed executeCommand -> first fire"),
    "RESULT_LATENCY_S":    ("common.config", "RESULT_LATENCY_S", "float", lambda v: 0 <= v <= 0.1, "s, assumed fire -> live result"),
    "BULK_RATE_BYTES_S":   ("common.config", "BULK_RATE_BYTES_S", "float", lambda v: 1e6 <= v <= 1e9, "B/s, after_loop transfer (planning)"),
    # ---- motion defaults (common.config; the experiments derive from these) ----
    "EXCURSION_M":         ("common.config", "EXCURSION_M", "float", lambda v: 0 < v <= _caps().HARD_MAX_EXCURSION_M, "m"),
    "EXCURSION_SPEED_M_S": ("common.config", "EXCURSION_SPEED_M_S", "float", lambda v: 0 < v <= _caps().HARD_MAX_SPEED_M_S, "m/s"),
    "MOVE_ACCEL_M_S2":     ("common.config", "MOVE_ACCEL_M_S2", "float", lambda v: 0 < v <= _caps().HARD_MAX_ACCEL_M_S2, "m/s^2"),
    "ROT_EXCURSION_RAD":   ("common.config", "ROT_EXCURSION_RAD", "float", lambda v: 0 < v <= _caps().HARD_MAX_ROT_RAD, "rad (placeholder)"),
    "ROT_SPEED_RAD_S":     ("common.config", "ROT_SPEED_RAD_S", "float", lambda v: 0 < v <= _caps().HARD_MAX_ANG_RAD_S, "rad/s (placeholder)"),
    "ROT_ACCEL_RAD_S2":    ("common.config", "ROT_ACCEL_RAD_S2", "float", lambda v: 0 < v <= _caps().HARD_MAX_ANG_ACCEL_RAD_S2, "rad/s^2"),
    "HOLD_S":              ("common.config", "HOLD_S", "float", lambda v: 0 < v <= 60, "s, hold at home"),
    "N_REPEATS":           ("common.config", "N_REPEATS", "int", lambda v: 1 <= v <= 50, "excursions per test phase"),
    "REF_CYCLES":          ("common.config", "REF_CYCLES", "int", lambda v: 1 <= v <= 50, "cycles in a reference phase"),
    "STAIR_HOLD_S":        ("common.config", "STAIR_HOLD_S", "float", lambda v: 0 < v <= 60, "s"),
    "STAIR_SPEED_M_S":     ("common.config", "STAIR_SPEED_M_S", "float", lambda v: 0 < v <= _caps().HARD_MAX_SPEED_M_S, "m/s"),
    "ELLIPSE_A_M":         ("common.config", "ELLIPSE_A_M", "float", lambda v: 0 < v <= _caps().HARD_MAX_EXCURSION_M / 2, "m, loop major semi-axis"),
    "ELLIPSE_B_M":         ("common.config", "ELLIPSE_B_M", "float", lambda v: 0 <= v <= _caps().HARD_MAX_EXCURSION_M / 2, "m, loop minor semi-axis"),
    "ELLIPSE_PERIOD_S":    ("common.config", "ELLIPSE_PERIOD_S", "float", lambda v: 1.0 <= v <= 20.0, "s"),
    "ELLIPSE_DWELL_FRAC":  ("common.config", "ELLIPSE_DWELL_FRAC", "float", lambda v: 0 <= v < 0.9, "of the period"),
    "PIVOT_MAX_RAD":       ("common.config", "PIVOT_MAX_RAD", "float", lambda v: 0 < v <= _caps().HARD_MAX_ROT_RAD, "rad, legacy pivot ramp"),
    "PIVOT_SPEED_RAD_S":   ("common.config", "PIVOT_SPEED_RAD_S", "float", lambda v: 0 < v <= _caps().HARD_MAX_ANG_RAD_S, "rad/s"),
    # ---- speckle pulses ----
    "CT_SPECKLE_S":        ("common.speckle_events", "CT_SPECKLE_S", "float", lambda v: 120e-9 <= v < _caps().CT_PERMISSION_S, "s"),
    "CT_FULL_S":           ("common.speckle_events", "CT_FULL_S", "float", lambda v: 120e-9 <= v < _caps().CT_PERMISSION_S, "s"),
    "GAIN_SPECKLE_DB":     ("common.speckle_events", "GAIN_SPECKLE_DB", "float", lambda v: -5.0 <= v <= 31.875, "dB"),
    "GAIN_FULL_DB":        ("common.speckle_events", "GAIN_FULL_DB", "float", lambda v: -5.0 <= v <= 31.875, "dB"),
    "DELTA_EV_S":          ("common.speckle_events", "DELTA_EV_S", "opt_float", lambda v: v is None or 0 < v <= 5e-3, "s, None = layer minimum"),
    "REPEAT_PRFS_HZ":      ("common.speckle_events", "REPEAT_PRFS_HZ", "floats", lambda v: all(0 < x <= 100 for x in v), "Hz, raw rates that get the 10 ms repeats"),
    "SPECKLE_RX_START_S":  ("common.speckle_events", "SPECKLE_RX_START_S", "float", lambda v: 0 <= v <= 1e-3, "s after the event's own fire"),
    "SPECKLE_RX_DURATION_S": ("common.speckle_events", "SPECKLE_RX_DURATION_S", "float", lambda v: 0 < v <= 1e-3, "s"),
    "REPEAT_DELAY_S":      ("common.speckle_events", "REPEAT_DELAY_S", "float", lambda v: 0 < v <= 0.05, "s"),
    "INCLUDE_FULL":        ("common.speckle_events", "INCLUDE_FULL", "bool", None, "E9 full-aperture event"),
    "RECORD_SPECKLE_EVENTS": ("common.events", "RECORD_SPECKLE_EVENTS", "bool", None, "raw mode records the speckle events"),
    # ---- experiment-specific motion ----
    "EXP1_STAIR_MODE":     ("exp1_motion_regimes", "STAIR_MODE", "choice:from_home|cumulative|sweep", None, "sweep: staircases, servo only"),
    "EXP1_STAIR_STEPS_M":  ("exp1_motion_regimes", "STAIR_STEPS_M", "floats", lambda v: all(0 < abs(x) <= _caps().HARD_MAX_EXCURSION_M for x in v), "m"),   # signed: a negative step goes to the - side of home
    "EXP1_STAIR_STEPS_RAD": ("exp1_motion_regimes", "STAIR_STEPS_RAD", "floats", lambda v: all(0 < abs(x) <= _caps().HARD_MAX_ROT_RAD for x in v), "rad"),
    "EXP1_STAIR_REPEATS":  ("exp1_motion_regimes", "STAIR_REPEATS", "int", lambda v: 1 <= v <= 20, ""),
    "EXP1_REF_STILL_S":    ("exp1_motion_regimes", "REF_STILL_S", "float", lambda v: 0 < v <= 60, "s, stationary reference set of the staircases"),
    "EXP1_DRIFT_STILL_S":  ("exp1_motion_regimes", "DRIFT_STILL_S", "float", lambda v: 0 < v <= 60, "s, drift set at home after a live staircase"),
    "EXP1_STAIR_MOVE_MODE": ("exp1_motion_regimes", "STAIR_MOVE_MODE", "choice:move_pose|servo", None, "staircase steps as blocking moves or streamed"),
    "EXP1_STILL_SETTLE_S": ("exp1_motion_regimes", "STILL_SETTLE_S", "float", lambda v: 0 <= v <= 60, "s, arm still at home before a still reference / drift records"),
    "EXP1_SWEEP_EXTENT_M": ("exp1_motion_regimes", "SWEEP_EXTENT_M", "float", lambda v: 0 < v <= _caps().HARD_MAX_EXCURSION_M, "m, sweep half-extent about home"),
    "EXP1_SWEEP_SPEED_M_S": ("exp1_motion_regimes", "SWEEP_SPEED_M_S", "float", lambda v: 0 < v <= _caps().HARD_MAX_SPEED_M_S, "m/s, sweep cruise speed"),
    "EXP1_SWEEP_CYCLES":   ("exp1_motion_regimes", "SWEEP_CYCLES", "int", lambda v: 1 <= v <= 100, "sweep cycles (-extent -> +extent -> -extent)"),
    "EXP1_SWEEP_EXTENT_RAD": ("exp1_motion_regimes", "SWEEP_EXTENT_RAD", "float", lambda v: 0 < v <= _caps().HARD_MAX_ROT_RAD, "rad, stair_rotation sweep half-angle about home"),
    "EXP1_SWEEP_ROT_SPEED_RAD_S": ("exp1_motion_regimes", "SWEEP_ROT_SPEED_RAD_S", "float", lambda v: 0 < v <= _caps().HARD_MAX_ANG_RAD_S, "rad/s, stair_rotation sweep cruise angular speed"),
    "EXP2_RESP_EXTENT_M":  ("exp2_respiration", "RESP_EXTENT_M", "floats", lambda v: len(v) == 3 and any(x > 0 for x in v) and all(0 <= x <= _caps().HARD_MAX_EXCURSION_M for x in v), "m, p-p per array axis (x, y, z), not all 0"),
    "EXP2_RESP_SIGN":      ("exp2_respiration", "RESP_SIGN", "floats", lambda v: len(v) == 3 and all(x in (-1.0, 1.0) for x in v), "+-1 per array axis, direction at inhale"),
    "EXP2_RESP_LAG_RAD":   ("exp2_respiration", "RESP_LAG_RAD", "floats", lambda v: len(v) == 3 and all(abs(x) <= np.pi for x in v), "rad, per-axis phase lag re the loop phase"),
    "EXP2_RESP_PERIOD_S":  ("exp2_respiration", "RESP_PERIOD_S", "float", lambda v: 0 < v <= 60, "s, one breath"),
    "EXP2_RESP_DWELL_FRAC": ("exp2_respiration", "RESP_DWELL_FRAC", "float", lambda v: 0 <= v < 1, "of the period, at home"),
    "EXP2_RESP_CYCLES":    ("exp2_respiration", "RESP_CYCLES", "int", lambda v: 1 <= v <= 200, "breaths per test phase"),
    "EXP2_RESP_AMP_SCALE_RANGE": ("exp2_respiration", "RESP_AMP_SCALE_RANGE", "floats", lambda v: len(v) == 2 and 0.2 <= v[0] <= v[1] <= 2.0, "(lo, hi) per-breath displacement scale"),
    "EXP2_RESP_PERIOD_SCALE_RANGE": ("exp2_respiration", "RESP_PERIOD_SCALE_RANGE", "floats", lambda v: len(v) == 2 and 0.2 <= v[0] <= v[1] <= 2.0, "(lo, hi) per-breath period scale"),
    "EXP2_RESP_VAR_SEED":  ("exp2_respiration", "RESP_VAR_SEED", "int", lambda v: v >= 0, "seed of the per-breath draws"),
    "EXP2_RAW_NO_SPECKLE": ("exp2_respiration", "RAW_NO_SPECKLE", "bool", None, "exp2 raw runs: interrogation pulse only (--no-speckle)"),
    "EXP2_REF_STILL_S":    ("exp2_respiration", "REF_STILL_S", "float", lambda v: 0 < v <= 60, "s, still reference at home before the breaths"),
    "EXP2_DRIFT_STILL_S":  ("exp2_respiration", "DRIFT_STILL_S", "float", lambda v: 0 < v <= 60, "s, still set at home after the breaths (live)"),
    "EXP2_STILL_SETTLE_S": ("exp2_respiration", "STILL_SETTLE_S", "float", lambda v: 0 <= v <= 60, "s, arm still at home before a still set records"),
    "EXP2_ARMONLY_TAIL_S": ("exp2_respiration", "ARMONLY_TAIL_S", "float", lambda v: 0 <= v <= 60, "s, arm-only run: hold at home after the last breath"),
    "EXP3_CONE_HALF_ANGLE_RAD": ("exp3_cone_pivot", "CONE_HALF_ANGLE_RAD", "float", lambda v: 0 < v <= _caps().HARD_MAX_ROT_RAD, "rad, cone half-angle"),
    "EXP3_CONE_AXIS_A":    ("exp3_cone_pivot", "CONE_AXIS_A", "floats", lambda v: len(v) == 3 and abs(float(np.linalg.norm(v)) - 1.0) <= 1e-6, "unit vector in the array frame, the rod's home direction"),
    "EXP3_CONE_PERIOD_S":  ("exp3_cone_pivot", "CONE_PERIOD_S", "float", lambda v: 0 < v <= 600, "s per azimuth revolution"),
    "EXP3_CONE_REVS":      ("exp3_cone_pivot", "CONE_REVS", "int", lambda v: 1 <= v <= 100, "revolutions at the half-angle"),
    "EXP3_CONE_RAMP_S":    ("exp3_cone_pivot", "CONE_RAMP_S", "float", lambda v: 0 < v <= 120, "s, spiral out / in"),
    "EXP3_CONE_DIRECTION": ("exp3_cone_pivot", "CONE_DIRECTION", "int", lambda v: v in (-1, 1), "+1 / -1, sense of the azimuth"),
    "EXP3_RAW_NO_SPECKLE": ("exp3_cone_pivot", "RAW_NO_SPECKLE", "bool", None, "exp3 raw runs: interrogation pulse only (--no-speckle)"),
    "EXP3_REF_STILL_S":    ("exp3_cone_pivot", "REF_STILL_S", "float", lambda v: 0 < v <= 60, "s, still reference at home before the cone"),
    "EXP3_DRIFT_STILL_S":  ("exp3_cone_pivot", "DRIFT_STILL_S", "float", lambda v: 0 < v <= 60, "s, still set at home after the cone (live)"),
    "EXP3_STILL_SETTLE_S": ("exp3_cone_pivot", "STILL_SETTLE_S", "float", lambda v: 0 <= v <= 60, "s, arm still at home before a still set records"),
    "EXP3_ARMONLY_TAIL_S": ("exp3_cone_pivot", "ARMONLY_TAIL_S", "float", lambda v: 0 <= v <= 60, "s, arm-only run: hold at home after the cone"),
    "LEGACY_LOOP_TEST_CYCLES": ("legacy_closed_loop", "TEST_CYCLES", "int", lambda v: 1 <= v <= 500, "loop cycles per test phase"),
    "LEGACY_LOOP_TILT_RAD": ("legacy_closed_loop", "LOOP_TILT_RAD", "float", lambda v: abs(v) <= np.pi / 2, "rad"),
    "LEGACY_PIVOT_TEST_REPEATS":   ("legacy_pivot", "TEST_REPEATS", "int", lambda v: 1 <= v <= 50, ""),
    "LEGACY_PIVOT_REF_REPEATS":    ("legacy_pivot", "REF_REPEATS", "int", lambda v: 1 <= v <= 50, ""),
    "LEGACY_PIVOT_STAIR_ANGLES_RAD": ("legacy_pivot", "STAIR_ANGLES_RAD", "floats", lambda v: all(0 < x <= _caps().HARD_MAX_ROT_RAD for x in v), "rad"),
    "LEGACY_PIVOT_STAIR_HOLD_S":   ("legacy_pivot", "STAIR_HOLD_S", "float", lambda v: 0 < v <= 60, "s"),
    "LEGACY_PIVOT_MATCH_DISTANCES_M": ("legacy_pivot", "MATCH_DISTANCES_M", "floats", lambda v: all(0 < x <= 0.2 for x in v), "m"),
    "LEGACY_PIVOT_MISSET_OFFSET_M": ("legacy_pivot", "MISSET_OFFSET_M", "float", lambda v: 0 < v <= 0.02, "m"),
    "EXP4_SPEEDS_M_S":     ("exp4_speckle_stress", "SPEEDS_M_S", "floats", lambda v: all(0 < x <= _caps().HARD_MAX_SPEED_M_S for x in v), "m/s"),
    "EXP4_DIST_M":         ("exp4_speckle_stress", "DIST_M", "float", lambda v: 0 < v <= _caps().HARD_MAX_EXCURSION_M, "m"),
    "EXP4_HOLD_S":         ("exp4_speckle_stress", "HOLD_S", "float", lambda v: 0 < v <= 60, "s"),
    # ---- analysis conventions ----
    "EXP1_HOME_TOL_M":     ("exp1_analysis", "HOME_TOL_M", "float", lambda v: 0 < v <= 5e-3, "m"),
    "EXP1_HOME_TOL_RAD":   ("exp1_analysis", "HOME_TOL_RAD", "float", lambda v: 0 < v <= np.deg2rad(5), "rad"),
    "EXP1_SPECS":          ("exp1_analysis", "SPECS", "floats", lambda v: all(0 < x < 1 for x in v), "matched specificities"),
    "LEGACY_LOOP_TOL_M":   ("legacy_closed_loop_analysis", "TOL_M", "float", lambda v: 0 < v <= 0.01, "m"),
    "LEGACY_LOOP_MATCHED_SPEC": ("legacy_closed_loop_analysis", "MATCHED_SPEC", "floats", lambda v: all(0 < x < 1 for x in v), ""),
    "LEGACY_PIVOT_HOME_TOL_M":     ("legacy_pivot_analysis", "HOME_TOL_M", "float", lambda v: 0 < v <= 5e-3, "m"),
    "LEGACY_PIVOT_HOME_TOL_RAD":   ("legacy_pivot_analysis", "HOME_TOL_RAD", "float", lambda v: 0 < v <= np.deg2rad(5), "rad"),
    "LEGACY_PIVOT_SPEC_TARGET":    ("legacy_pivot_analysis", "SPEC_TARGET", "float", lambda v: 0 < v < 1, ""),
    "EXP4_HOME_TOL_M":     ("exp4_speckle_analysis", "HOME_TOL_M", "float", lambda v: 0 < v <= 5e-3, "m"),
    "EXP4_HOME_TOL_RAD":   ("exp4_speckle_analysis", "HOME_TOL_RAD", "float", lambda v: 0 < v <= np.deg2rad(5), "rad"),
    "EXP4_SPECS":          ("exp4_speckle_analysis", "SPECS", "floats", lambda v: all(0 < x < 1 for x in v), ""),
    # ---- set by the master, not by the user ----
    "SAVE_DIR":            ("common.config", "SAVE_DIR", "path", lambda v: os.path.isabs(v), "run files go to <SAVE_DIR>/<day>/"),
}
INTERNAL = ("SAVE_DIR",)


def convert(name: str, value):
    """Type-check and convert one value; range-check it.

    :param name: REGISTRY key
    :type name: str
    :param value: JSON value
    :returns: value as the module stores it
    :raises SettingsError: unknown, wrong type, out of range
    """
    if name not in REGISTRY:
        raise SettingsError(f"unknown setting {name!r}")
    _, _, kind, check, _ = REGISTRY[name]
    num = (int, float, np.integer, np.floating)
    try:
        if kind == "float":
            if isinstance(value, bool) or not isinstance(value, num):
                raise TypeError
            out = float(value)
        elif kind == "int":
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError
            out = int(value)
        elif kind == "bool":
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError
            out = bool(value)
        elif kind == "opt_float":
            if value is not None and (isinstance(value, bool) or not isinstance(value, num)):
                raise TypeError
            out = None if value is None else float(value)
        elif kind == "floats":
            if isinstance(value, (str, bytes)) or not all(isinstance(x, num) and not isinstance(x, bool) for x in value):
                raise TypeError
            out = tuple(float(x) for x in value)
            if not out:
                raise TypeError
        elif kind in ("str", "path"):
            if not isinstance(value, str):
                raise TypeError
            out = value
        elif kind.startswith("choice:"):
            if value not in kind[7:].split("|"):
                raise SettingsError(f"{name} = {value!r} not one of {kind[7:].split('|')}")
            out = value
        else:
            raise SettingsError(f"{name}: unknown kind {kind}")
    except (TypeError, ValueError):
        raise SettingsError(f"{name} = {value!r}: expected {kind}") from None
    if check is not None and not check(out):
        raise SettingsError(f"{name} = {value!r} out of range (hard limits are not overridable)")
    return out


def load(path: str | None = None) -> dict:
    """Read and fully validate a settings file (default: the one named by VPETS_SETTINGS).

    :returns: {NAME: converted value}; {} without a file
    :rtype: dict
    :raises SettingsError: anything wrong
    """
    path = path or os.environ.get(ENV_VAR)
    if not path:
        return {}
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise SettingsError(f"settings file {path}: {exc}") from exc
    if not isinstance(d, dict) or d.get("schema") != SCHEMA or not isinstance(d.get("settings"), dict):
        raise SettingsError(f"settings file {path}: not a {SCHEMA} file")
    return {k: convert(k, v) for k, v in d["settings"].items()}


_APPLIED: dict = {}


def apply(g: dict, module: str) -> dict:
    """Overwrite ``module``'s constants (its globals ``g``) from the active settings file.

    :param g: the module's globals()
    :type g: dict
    :param module: its REGISTRY module key
    :type module: str
    :returns: {attribute: value} applied
    :rtype: dict
    """
    vals = load()
    out = {}
    for name, v in vals.items():
        mod, attr, kind, _, _ = REGISTRY[name]
        if mod != module:
            continue
        if attr not in g:
            raise SettingsError(f"{name}: {module} has no constant {attr}")
        cur = g[attr]
        if isinstance(cur, np.ndarray):
            v = np.asarray(v, dtype=cur.dtype)
        g[attr] = v
        out[attr] = v
    _APPLIED[module] = out
    return out


def active() -> dict:
    """:returns: {"path": settings file or None, "settings": validated values} for run-file params
    :rtype: dict
    """
    p = os.environ.get(ENV_VAR)
    vals = load(p) if p else {}
    return {"path": p, "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vals.items()}}


def write(path: str, values: dict) -> str:
    """Validate and write a settings file.

    :param path: destination
    :type path: str
    :param values: {NAME: value}
    :type values: dict
    :returns: path
    :rtype: str
    """
    conv = {k: convert(k, v) for k, v in values.items()}
    with open(path, "w") as f:
        json.dump({"schema": SCHEMA, "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conv.items()}},
                  f, indent=1)
    return path
