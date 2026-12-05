"""Steering-location partitions for motion tracking, host side.

The path: ``Transducer.setSteeringLocPartitionParams`` -> backend
``PhaseLocDataOpMsgs.setSteeringPartition`` -> client ``setSteeringLocPartitionSizes_f``;
``uploadSteeringLocs`` -> ``setSteeringLocs`` -> ``getSteeringLocs_f``;
``feedback.steerToPartition`` on the resume -> ``resumeMsgHandler_f``;
``setActiveSteeringPartition`` -> ``InteractiveCmdMsgs.setActiveSteerigPartition``.

Pinned here: the FMSG the backend builds (u8[2] count, u8[3] active, u32[1] size,
u32[2] mem_idx0), the refusals the backend makes before a board would (each a
``CommandValidationError``, nothing sent), clearing, and the partition count the
Transducer records for ``steerToPartition`` to check against. The board side
(offsets, the resume switch, the location index within a partition, out-of-range)
is partition_harness.c (this directory); the resume reaching every board is
hil_fakeboard_partition_resume.py::test_steering_partition_resume_reaches_every_board.

No hardware, no sockets: ``GLOBAL.ARRAY`` is a SimpleNamespace recording what would
have been sent (the pattern of test_validation_errors.py).
"""
import types

import numpy as np
import pytest

import histotripsy.backend.CommandGeneratorsAndModifiers as CGM
import histotripsy.backend.globals as GLOBAL
import histotripsy.utils.domain.models as models
from histotripsy.backend.ArrayServerHandler import InteractiveCmdMsgs as ICM
from histotripsy.backend.ArrayServerHandler import PhaseLocDataOpMsgs as PLD
from histotripsy.utils.clientObjects.constants import MAX_STEERING_LOCS
from histotripsy.utils.clientObjects.enums import (
  MSG_ROOT_CASES, MSG_SUBCASES_INTERACTIVE_COMMANDS, MSG_SUBCASES_PHASE_LOC_DATA_OPS, RunModes)
from histotripsy.utils.clientObjects.structures import FMSG_t
from histotripsy.utils.domain.errors import CommandValidationError

from _fakelink import make_transducer


@pytest.fixture
def array(monkeypatch):
  sent = []

  def trySendMsgToAllBoards(fmsg, *a, **kw):
    sent.append((FMSG_t.from_buffer_copy(bytes(fmsg)), kw.get("bigMessage")))
    return RunModes.ACTIVE

  arr = types.SimpleNamespace(nSteeringPartitions=1, steeringPartitionBase=0, steeringPartitionSize=0,
                              steeringPartitionEnd=0, nSteeringLocs=None, loopSteeredFires=[],
                              valuesQueried=0, trySendMsgToAllBoards=trySendMsgToAllBoards, sent=sent,
                              system=types.SimpleNamespace(
                                hardware_defaults=types.SimpleNamespace(tx_clock_speed=100e6, output_trigger_count=2),
                                pcc=types.SimpleNamespace(ct_min=120e-9)),
                              inFastModify=False)
  monkeypatch.setattr(GLOBAL, "ARRAY", arr, raising=False)
  return arr


def _params(**data):
  fmsg = FMSG_t()
  fmsg.u8[0] = MSG_ROOT_CASES.CASE_PHASE_LOC_DATA_OPS
  fmsg.u8[1] = MSG_SUBCASES_PHASE_LOC_DATA_OPS.SUBCASE_PARTITION_STEERING_LOCS_FOR_MOTION_TRACKING
  return PLD.setSteeringPartition(None, fmsg, data)


def _upload(n):
  fmsg = FMSG_t()
  fmsg.u8[0] = MSG_ROOT_CASES.CASE_PHASE_LOC_DATA_OPS
  fmsg.u8[1] = MSG_SUBCASES_PHASE_LOC_DATA_OPS.SUBCASE_GET_STEERING_LOCS
  return PLD.setSteeringLocs(None, fmsg, {"sl": np.arange(3.0 * n).reshape(n, 3) + 1.0, "units": "mm"})


def _switch(idx):
  fmsg = FMSG_t()
  fmsg.u8[0] = MSG_ROOT_CASES.CASE_INTERACTIVE_COMMANDS
  fmsg.u8[1] = MSG_SUBCASES_INTERACTIVE_COMMANDS.SUBCASE_SET_ACTIVE_STEERING_PARTITION
  return ICM.setActiveSteerigPartition(None, fmsg, {"partIdx": idx})


def test_partition_message_fields(array):
  _upload(5 + 3 * 4)
  _params(num_partitions=3, locs_per_partition=4, mem_idx0=5, active_part=2)
  m, _ = array.sent[-1]
  assert (m.u8[2], m.u8[3], m.u32[1], m.u32[2]) == (3, 2, 4, 5)
  assert (array.nSteeringPartitions, array.steeringPartitionBase, array.steeringPartitionSize,
          array.steeringPartitionEnd) == (3, 5, 4, 17)


def test_state_recorded_only_when_the_send_succeeds(array):
  array.trySendMsgToAllBoards = lambda *a, **kw: RunModes.DISCONNECT
  _upload(12)
  _params(num_partitions=3, locs_per_partition=4)
  assert (array.nSteeringLocs, array.nSteeringPartitions, array.steeringPartitionSize,
          array.steeringPartitionEnd) == (None, 1, 0, 0)


@pytest.mark.parametrize("data", [{}, {"num_partitions": 1}, {"num_partitions": 0, "locs_per_partition": 0}])
def test_clear_sends_zero_zero(array, data):
  # (1, 0) is what "not partitioning" looks like from the defaults; the client refuses
  # it (partition_harness.c, step 7), so the backend sends the clear (0, 0) instead.
  array.nSteeringPartitions = 3
  _params(**data)
  m, _ = array.sent[-1]
  assert (m.u8[2], m.u8[3], m.u32[1], m.u32[2]) == (0, 0, 0, 0)
  assert (array.nSteeringPartitions, array.steeringPartitionEnd) == (1, 0)


@pytest.mark.parametrize("data, match", [
  ({"num_partitions": 3, "locs_per_partition": 4, "active_part": 3}, "active_part"),
  ({"num_partitions": 3, "locs_per_partition": 4, "active_part": -1}, "active_part"),
  ({"num_partitions": 256, "locs_per_partition": 4}, r"\[1, 255\]"),
  ({"num_partitions": -1, "locs_per_partition": 4}, r"\[1, 255\]"),
  ({"num_partitions": 3, "locs_per_partition": 0, "mem_idx0": 2}, r"\[1, 255\]"),
  ({"num_partitions": 3, "locs_per_partition": 4, "mem_idx0": -1}, "mem_idx0 >= 0"),
  ({"num_partitions": 3.0, "locs_per_partition": 4}, "must be ints"),
  ({"num_partitions": 3, "locs_per_partition": True}, "must be ints"),
  ({"num_partitions": 255, "locs_per_partition": MAX_STEERING_LOCS // 255 + 1}, "the most is"),
])
def test_bad_params_refused_and_nothing_sent(array, data, match):
  with pytest.raises(CommandValidationError, match=match):
    _params(**data)
  assert not array.sent and array.nSteeringPartitions == 1


def test_numpy_ints_accepted(array):
  _params(num_partitions=np.int64(2), locs_per_partition=np.int32(8))
  m, _ = array.sent[-1]
  assert (m.u8[2], m.u32[1]) == (2, 8)


def test_partitions_must_fit_the_uploaded_table_either_order(array):
  _upload(12)
  with pytest.raises(CommandValidationError, match="12 steering locations are uploaded"):
    _params(num_partitions=3, locs_per_partition=4, mem_idx0=1)
  _params(num_partitions=3, locs_per_partition=4)              # exactly fits
  with pytest.raises(CommandValidationError, match="span 12 rows"):
    _upload(11)
  assert array.nSteeringLocs == 12                             # the refused upload changed nothing
  _upload(24)                                                  # a longer table is fine


def test_partitions_before_any_upload_are_not_checked_here(array):
  # Unknown table (None): the boards may hold one from an earlier session, and the
  # client checks it (ERR_ILLEGAL_SET_FOCAL_LOCATION_PARTITION_VALUES).
  _params(num_partitions=3, locs_per_partition=4)
  assert array.sent


def test_interactive_switch_range(array):
  _params(num_partitions=3, locs_per_partition=4)
  _switch(np.int64(2))
  assert array.sent[-1][0].u8[10] == 2
  n = len(array.sent)
  for bad in (3, -1, 1.0, True, None):
    with pytest.raises(CommandValidationError, match=r"\[0, 2\]"):
      _switch(bad)
  assert len(array.sent) == n


def test_transducer_records_partition_count_only_when_accepted():
  t, link = make_transducer()
  t.nSteeringPartitions = None
  t.setSteeringLocPartitionParams(num_partitions=4, locs_per_partition=10)
  assert t.nSteeringPartitions == 4
  rec = link.records[-1]
  assert rec["payload"] == {"num_partitions": 4, "locs_per_partition": 10, "mem_idx0": 0, "active_part": 0}
  t.setSteeringLocPartitionParams()
  assert t.nSteeringPartitions == 1


def test_transducer_keeps_partition_count_when_backend_refuses(monkeypatch):
  t, _ = make_transducer()
  t.nSteeringPartitions = 3

  def refuse(*a, **kw):
    raise CommandValidationError("refused")
  monkeypatch.setattr(t, "setArraySetting", refuse)
  with pytest.raises(CommandValidationError):
    t.setSteeringLocPartitionParams(num_partitions=9, locs_per_partition=1, active_part=9)
  assert t.nSteeringPartitions == 3


# ---------------------------------------------------------------------------
# loop-steered fires against the partitions (backend models.py _pack_fireAt)
# ---------------------------------------------------------------------------

def _sync(array, loops):
  """A backend Sync (templated: no begin sent) whose CMDList resolves loops by name."""
  sync = CGM.SyncPrivate(None, None, templated=True)
  sync.array, sync.name = array, "acq"
  sync.CMDList = types.SimpleNamespace(findCommandOrRefuse=lambda name, cls: loops[name])
  return sync


def _loop(name, endVal, name_id):
  return types.SimpleNamespace(name=name, endVal=endVal, name_id=name_id)


def test_fire_loop_longer_than_a_partition_is_refused_at_build(array):
  _params(num_partitions=3, locs_per_partition=8)
  loops = {"loc": _loop("loc", 9, 3), "ok": _loop("ok", 8, 4)}
  sync = _sync(array, loops)
  n = len(array.sent)
  with pytest.raises(CommandValidationError, match="endVal must be <= 8"):
    sync.fireAt(loc="loc", ct=0.5e-6)
  with pytest.raises(CommandValidationError, match="endVal must be <= 8"):
    sync.fireAt(memidx=0, ctfromidx="loc")
  assert len(array.sent) == n and not array.loopSteeredFires
  sync.fireAt(loc="ok", ct=0.5e-6)
  assert array.loopSteeredFires[-1]["offsets"] == {0, 8, 16}


def test_partition_change_must_stay_inside_built_fires(array):
  _upload(32)
  _params(num_partitions=3, locs_per_partition=8)                  # rows 0, 8, 16
  _sync(array, {"loc": _loop("loc", 8, 3)}).fireAt(loc="loc", ct=0.5e-6)
  _params(num_partitions=2, locs_per_partition=8, mem_idx0=8)      # 8, 16: inside
  _params()                                                        # clear -> 0: inside
  n = len(array.sent)
  with pytest.raises(CommandValidationError, match="before building"):
    _params(num_partitions=3, locs_per_partition=8, mem_idx0=4)    # 4, 12, 20: not built for
  with pytest.raises(CommandValidationError, match="more than locs_per_partition"):
    _params(num_partitions=4, locs_per_partition=4)                # loop of 8 > 4
  assert len(array.sent) == n and array.steeringPartitionSize == 0


def test_fire_built_unpartitioned_blocks_partitioning(array):
  # It would be offset by the active partition when it runs, outside its bounds.
  _upload(24)
  _sync(array, {"loc": _loop("loc", 8, 3)}).fireAt(loc="loc", ct=0.5e-6)
  with pytest.raises(CommandValidationError, match="before building(.|\n)*disconnect and reconnect"):
    _params(num_partitions=3, locs_per_partition=8)
  _params(num_partitions=1, locs_per_partition=8)                  # one partition at row 0: fine


def test_modify_loop_past_a_partition_is_refused(array):
  _params(num_partitions=3, locs_per_partition=8)
  loop = CGM.LoopPrivate.__new__(CGM.LoopPrivate)          # only what modifyLoop reads first
  loop._onBackend, loop.array, loop.name, loop.endVal, loop.name_id = True, array, "loc", 8, 3
  _sync(array, {"loc": loop}).fireAt(loc="loc", ct=0.5e-6)
  with pytest.raises(CommandValidationError, match="endVal must be <= 8"):
    loop.modifyLoop(endVal=9)
  assert loop.endVal == 8 and not getattr(loop, "modifying", False)


def _builtLoop(array, endVal):
  loop = CGM.LoopPrivate.__new__(CGM.LoopPrivate)          # only what modifyLoop reads first
  loop._onBackend, loop.array, loop.name, loop.endVal, loop.name_id = True, array, "loc", endVal, 3
  _sync(array, {"loc": loop}).fireAt(loc="loc", ct=0.5e-6)
  return loop


class _PastTheCheck(Exception):
  pass


def test_modify_loop_above_its_built_end_is_refused_when_partitioned(array, monkeypatch):
  # max_t_nuc / tx_sub.max_pd were taken over rows up to the built endVal and are not
  # recomputed on a modify, so even an endVal that still fits a partition is refused.
  _params(num_partitions=3, locs_per_partition=8)
  loop = _builtLoop(array, 4)
  with pytest.raises(CommandValidationError, match="built with endVal=4"):
    loop.modifyLoop(endVal=6)
  assert loop.endVal == 4 and not getattr(loop, "modifying", False)
  monkeypatch.setattr(models, "refuseIfRendezvousOpen", lambda *a: (_ for _ in ()).throw(_PastTheCheck()))
  with pytest.raises(_PastTheCheck):
    loop.modifyLoop(endVal=3)                                       # down: allowed


def test_modify_loop_above_its_built_end_unpartitioned_is_unchanged(array, monkeypatch):
  # Pre-existing behaviour, left as it is: without partitions the modify is not checked.
  loop = _builtLoop(array, 4)
  monkeypatch.setattr(models, "refuseIfRendezvousOpen", lambda *a: (_ for _ in ()).throw(_PastTheCheck()))
  with pytest.raises(_PastTheCheck):
    loop.modifyLoop(endVal=6)


def test_connect_clears_every_boards_partitions_and_the_backend_state():
  # DESIGN.md D12: partitions an earlier session left on the boards must not steer this one.
  from histotripsy.backend.ArrayAndSocketDefsAndSetupFunctions import Array
  sent = []
  arr = Array.__new__(Array)
  arr.sendMsgToAllBoards = lambda fmsg, *a, **kw: sent.append(FMSG_t.from_buffer_copy(bytes(fmsg)))
  arr.nSteeringPartitions, arr.steeringPartitionBase, arr.steeringPartitionSize = 3, 8, 8
  arr.steeringPartitionEnd = 32
  arr.clearSteeringPartitionsOnConnect()
  (m,) = sent
  assert (m.u8[0], m.u8[1]) == (MSG_ROOT_CASES.CASE_PHASE_LOC_DATA_OPS,
                                MSG_SUBCASES_PHASE_LOC_DATA_OPS.SUBCASE_PARTITION_STEERING_LOCS_FOR_MOTION_TRACKING)
  assert (m.u8[2], m.u8[3], m.u32[1], m.u32[2]) == (0, 0, 0, 0)
  assert (arr.nSteeringPartitions, arr.steeringPartitionBase, arr.steeringPartitionSize,
          arr.steeringPartitionEnd) == (1, 0, 0, 0)


def test_setup_array_clears_partitions_before_answering_the_connect():
  # Stands in, where the fake boards cannot run, for test_hil_fakeboard's connect check:
  # the clear is part of setupArray, after the buffer sizing and before the modify probe,
  # so before the connect is answered and before anything of the session can be built.
  import inspect
  from histotripsy.backend.ArrayAndSocketDefsAndSetupFunctions import Array
  src = inspect.getsource(Array.setupArray)
  i = src.index("self.clearSteeringPartitionsOnConnect()")
  assert src.index("SUBCASE_UPDATE_ALLOCATED_DATA_BUFFER_MAX") < i < src.index("_StagedModify.probe(self)")
