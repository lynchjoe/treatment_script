"""Fake-board check: a partition stamped with steerToPartition reaches every board, per pulse.

Extracted from sukesChip tests/test_hil_fakeboard.py. Reuses that module's fixtures and
RealtimeRecorder, so it runs only against a sukesChip checkout (conftest.py here puts
$SUKESCHIP and $SUKESCHIP/tests on sys.path) and needs the fake-board loopback aliases.
"""
import numpy as np

from test_hil_fakeboard import (  # noqa: F401  (fixtures are found by name)
  RealtimeRecorder, _hang_dump, loopback, make_fake_array, make_transducer,
)


def _partitionSetups(board):
  """(count, active, size, mem_idx0) of every steering-partition message, in order."""
  import ctypes
  from histotripsy.utils.clientObjects.structures import FMSG_t
  return [(m.u8[2], m.u8[3], m.u32[1], m.u32[2])
          for m in (FMSG_t.from_buffer_copy(raw[:ctypes.sizeof(FMSG_t)])
                    for (_, sname), raw in zip(board.received, board.received_raw)
                    if sname == "SUBCASE_PARTITION_STEERING_LOCS_FOR_MOTION_TRACKING")]


class PartitionStamper(RealtimeRecorder):
  """Stamps feedback.steerToPartition(STAMPS[i]) in the i-th onData."""
  STAMPS = (2, 0, 1, 1, 2)

  def onData(self):
    self.feedback.steerToPartition(self.STAMPS[(self.data_calls) % len(self.STAMPS)])
    return super().onData()


def _partitionResumes(board):
  """set_active_steering_partition of every resume carrying the partition flag, in order."""
  import ctypes
  from histotripsy.utils.clientObjects.enums import MSG_SUBSUBCASES_RESUME_CMD as RF
  from histotripsy.utils.clientObjects.structures import RESUMEMessage_t
  n = ctypes.sizeof(RESUMEMessage_t)
  out = []
  for (_, sname), raw in zip(board.received, board.received_raw):
    if sname == "SUBCASE_RESUME_PROGRAM":
      r = RESUMEMessage_t.from_buffer_copy(raw[:n])
      if r.resume_flags & RF.RESUME_FLAGS_SET_ACTIVE_STEERING_PARTITION:
        out.append(int(r.set_active_steering_partition))
  return out


def test_steering_partition_resume_reaches_every_board(make_fake_array, make_transducer):
  """Partitions set, K partitions uploaded, steerToPartition stamped in every onData.

  Every board receives the partition setup with the fields the client reads (u8[2]
  count, u8[3] active, u32[1] size, u32[2] mem_idx0) and, per pulse, ONE resume
  carrying the stamped partition: the same sequence on every board, which is what
  makes all boards switch on the same pulse. The fakes do not steer; what the client
  does with the index is partition_harness.c (this directory).
  """
  K, N, n_pulses = 3, 4, len(PartitionStamper.STAMPS)
  fake = make_fake_array(pulses=n_pulses)
  rec = PartitionStamper()
  t = make_transducer(rec)
  t.connectToFpgas(dont_use_udp_socket=True)
  t.clearStartupErrorMsgs()
  t.setActiveTransducers(np.arange(0, t.nEls, 1, dtype=np.int16))
  cube = np.stack(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [0.0]), -1).reshape(-1, 3)    # (N, 3) mm
  t.uploadSteeringLocs(np.concatenate([cube + (0, 0, 5.0 * k) for k in range(K)]), units="mm")
  t.setSteeringLocPartitionParams(num_partitions=K, locs_per_partition=N, active_part=1)
  assert t.nSteeringPartitions == K
  with t.startLoop(name="outer", endVal=1) as outer:
    with outer.startLoop(name="rep", endVal=n_pulses) as iters:
      with iters.beginSyncCmd(name="acq") as s:
        s.fireAt(loc="rep", ct=0.5e-6)
        s.beginDataAcq(duration=400 / 10e6, sampling_freq=10e6, gain=20, fpga_ops=[0],
                       transfer_data=['now'])
        s.set_prf(200)
  t.executeCommand("rep", return_now=0, enable_status_report_on_timeout=1,
                   send_timeout_messages_to_server=1, completion_timeout=30)
  assert t.completed, fake.dumpLogs()
  for b in fake:
    # the clear on connect, then this test's setup
    assert _partitionSetups(b) == [(0, 0, 0, 0), (K, 1, N, 0)], fake.dumpLogs()
    assert _partitionResumes(b) == list(PartitionStamper.STAMPS), (b.board_num, _partitionResumes(b))
