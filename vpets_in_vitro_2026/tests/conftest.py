"""Hardware-free fixtures. Nothing here connects to the robot, the boards or the supply."""

import json
import os
import sys

import numpy as np
import pytest

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import array_io, calibration  # noqa: E402
from common.synthetic import SyntheticModel  # noqa: E402

N_CH_TEST = 16          # reduced channel count for speed
N_SCAT_TEST = 4000      # reduced scatterer count for speed


@pytest.fixture(scope="session")
def fake_cal() -> dict:
    return calibration.fake_calibration()


@pytest.fixture
def cal_path(tmp_path, fake_cal) -> str:
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(fake_cal))
    return str(p)


@pytest.fixture(scope="session")
def frames(fake_cal):
    return calibration.frames(fake_cal)


@pytest.fixture(scope="session")
def envelope(fake_cal):
    return calibration.envelope(fake_cal)


@pytest.fixture(scope="session")
def channels_small():
    return array_io.load_channel_map(max_channels=N_CH_TEST)


@pytest.fixture(scope="session")
def element_table():
    return array_io.load_element_table()


@pytest.fixture(scope="session")
def model_small(channels_small, element_table):
    return SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"],
                          ~element_table["bad_tx"], n_scatterers=N_SCAT_TEST, seed=1,
                          scale_event=array_io.interrogation_event())


@pytest.fixture
def rng():
    return np.random.default_rng(0)
