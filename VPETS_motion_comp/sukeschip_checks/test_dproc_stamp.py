"""beginSyncCmd(stamp_loop='<loop>'): the begin message carries the loop, and the result header carries the stamp.

The board side (the index captured when the command is armed equals the row the next
loc='<loop>' fire of the same iteration reads, across wrap, withheld iterations and
partitions; stamp_count +1 per result and 1 again at the next program start) is
partition_harness.c (this directory) step 14.
"""
import ctypes
import os
import pathlib
import re
import socket
import types

import pytest

import histotripsy.backend.CommandGeneratorsAndModifiers as CGM
import histotripsy.backend.globals as GLOBAL
from histotripsy.backend import TalkbackMsgHandler as TMH
from histotripsy.utils.clientObjects.constants import (CLIENT_FEATURE_AFTER_LOOP_FLUSH_EVERY,
                                                       CLIENT_FEATURE_DPROC_STAMP, DPROC_STAMP_FLAG_SET,
                                                       STAMP_DPROC_LOOP_SET)
from histotripsy.utils.clientObjects.enums import MSG_ROOT_CASES, MSG_SUBCASES_TALKBACK_MSG, RunModes
from histotripsy.utils.clientObjects.structures import BEGINSyncCmdMsg_t, DATAProcResultHeaderMsg_t
from histotripsy.utils.domain import models
from histotripsy.utils.domain.errors import CommandValidationError
from histotripsy.utils.net.ipc import CLIENT_DATA_PROC_RESULTS_SIZE

CLIENT = pathlib.Path(os.environ["SUKESCHIP"]) / "histotripsy/client"   # set by conftest.py


def _loop(name, name_id):
  loop = object.__new__(models.Loop)        # findCommandOrRefuse needs a real Loop, nothing more
  loop.name, loop.name_id = name, name_id
  return loop


def _begin(features=CLIENT_FEATURE_DPROC_STAMP, **kw) -> BEGINSyncCmdMsg_t:
  """The BEGINSyncCmdMsg_t a backend Sync sends for these keywords, with loop 'locs' (id 21) built."""
  sent = []

  def trySendMsgToAllBoards(fmsg, *a, **k):
    sent.append(bytes(fmsg))
    return RunModes.ACTIVE

  array = types.SimpleNamespace(trySendMsgToAllBoards=trySendMsgToAllBoards, clientFeatures=features)
  parent = types.SimpleNamespace(array=array)
  cmdlist = types.SimpleNamespace(cmdlist=[_loop("locs", 21), _loop("passes", 20)],
                                  refuseTakenName=lambda *a: None)
  cmdlist.findCommandOrRefuse = lambda name, typ: models.CMDList.findCommandOrRefuse(cmdlist, name, typ)
  CGM.SyncPrivate(parent, cmdlist, name="interrog", **kw)
  (raw,) = sent
  return BEGINSyncCmdMsg_t.from_buffer_copy(raw)


# --- encoding -------------------------------------------------------------------

def test_without_the_option_the_message_is_unchanged():
  """Off, nothing moves: the goldens (test_backend_generators) pin the rest."""
  assert bytes(_begin()) == bytes(_begin(stamp_loop=None)) == bytes(_begin(features=0))
  assert list(_begin().u32) == [0, 0, 0, 0]


@pytest.mark.parametrize("name,name_id", [("locs", 21), ("passes", 20)])
def test_loop_id_rides_u32_1_with_the_set_bit(name, name_id):
  m, plain = _begin(stamp_loop=name), _begin()
  assert m.u32[1] == STAMP_DPROC_LOOP_SET | name_id
  off = BEGINSyncCmdMsg_t.u32.offset + 4         # byte 28; everything else as without the option
  assert off == 28 and bytes(m)[:off] == bytes(plain)[:off] and list(m.u32[2:]) == [0, 0]
  assert m.u32[0] == 0


def test_composes_with_clear_user_flag_after():
  m = _begin(stamp_loop="locs", clear_user_flag_after=201)
  assert m.u32[0] == 0x100 | 201 and m.u32[1] == STAMP_DPROC_LOOP_SET | 21


@pytest.mark.parametrize("bad", ["", 3, ("locs",), True])
def test_bad_name_refused(bad):
  with pytest.raises(CommandValidationError, match="stamp_loop"):
    _begin(stamp_loop=bad)


def test_unknown_loop_refused_and_nothing_sent():
  with pytest.raises(CommandValidationError, match="no Loop command named 'lcos'"):
    _begin(stamp_loop="lcos")


@pytest.mark.parametrize("features", [0, CLIENT_FEATURE_AFTER_LOOP_FLUSH_EVERY])
def test_client_without_the_stamp_refused(features):
  with pytest.raises(CommandValidationError, match="CLIENT_FEATURE_DPROC_STAMP"):
    _begin(features=features, stamp_loop="locs")


def test_builder_passes_it_through():
  got = {}

  class B(models.BlockBuilderMixin):
    def _beginSync(self, kw):
      got.update(kw)

  B().beginSyncCmd("interrog", stamp_loop="locs")
  assert got == {"name": "interrog", "stamp_loop": "locs"}
  got.clear()
  B().beginSyncCmd("interrog")
  assert "stamp_loop" not in got


def test_mirrors_the_client_constants():
  src = (CLIENT / "defined_vals_and_macros.h").read_text()
  define = lambda n: int(re.search(rf"#define {n}\s+\(\s*(0x[0-9A-Fa-f]+)\s*\)", src).group(1), 16)
  assert define("STAMP_DPROC_LOOP_SET") == STAMP_DPROC_LOOP_SET
  assert define("CLIENT_FEATURE_DPROC_STAMP") == CLIENT_FEATURE_DPROC_STAMP
  assert define("DPROC_STAMP_FLAG_SET") == DPROC_STAMP_FLAG_SET
  assert re.search(r"#define CLIENT_FEATURES\s+\([^)]*CLIENT_FEATURE_DPROC_STAMP", src)


# --- the result header ----------------------------------------------------------

def test_header_layout():
  """Still 60 bytes: the flag in the old blnk8 byte, the stamp over steering_loc."""
  H = DATAProcResultHeaderMsg_t
  assert ctypes.sizeof(H) == CLIENT_DATA_PROC_RESULTS_SIZE == 60
  assert (H.accumulator_id.offset, H.stamp_flags.offset, H.steering_loc.offset, H.stamp_loop_idx.offset,
          H.stamp_count.offset, H.stamp_reserved.offset, H.f.offset, H.u32.offset) == (6, 7, 8, 8, 12, 16, 20, 20)
  assert not hasattr(H, "blnk8")


def test_stamp_overlays_steering_loc_and_leaves_f_alone():
  h = DATAProcResultHeaderMsg_t()
  h.steering_loc.x = 1.0
  h.f[0] = 2.5
  h.stamp_flags, h.stamp_loop_idx, h.stamp_count = DPROC_STAMP_FLAG_SET, 3, 17
  raw = bytes(h)
  assert raw[7] == DPROC_STAMP_FLAG_SET
  assert raw[8:20] == (3).to_bytes(4, "little") + (17).to_bytes(4, "little") + bytes(4)
  assert h.f[0] == 2.5 and h.steering_loc.x != 1.0


def _hdr(idx, count, f0=0.0, stamped=True) -> bytes:
  h = DATAProcResultHeaderMsg_t()
  h.header_case = MSG_ROOT_CASES.CASE_TALKBACK_MSG
  h.header_subcase = MSG_SUBCASES_TALKBACK_MSG.SUBCASE_RETURN_DATA_PROC_RESULTS
  h.f[0], h.f[9] = f0, -1.0
  if stamped:
    h.stamp_flags = DPROC_STAMP_FLAG_SET
    h.stamp_loop_idx, h.stamp_count = idx, count
  return bytes(h)


class _Board:
  def __init__(self, n):
    self.boardN, self.dprocmsg, self.accumulated_dproc_results, self.CliResponded = n, None, None, False


class _Array:
  def __init__(self, n):
    self.boardQuick = [_Board(i) for i in range(n)]
    self.written = []
    self.clientDataProcResults = types.SimpleNamespace(write=lambda b, off: self.written.append((b, off)))
    self.socks, self.nActive = {}, n

  def __getitem__(self, i):
    return self.boardQuick[i]

  def __iter__(self):
    return iter(self.boardQuick)

  def allBoardsCliResponded(self):
    return all(b.CliResponded for b in self.boardQuick)

  def resetCliResponded(self):
    for b in self.boardQuick:
      b.CliResponded = False


def test_backend_reads_and_publishes_the_stamp_per_board(monkeypatch):
  """TCP path: each board's 60 bytes are read whole (the next message is left on the
  socket), and the published buffer, cut per board as the user process cuts it
  (dataProcessor.__getClientDataProcResults), gives each board's own stamp."""
  array = _Array(2)
  monkeypatch.setattr(GLOBAL, "ARRAY", array, raising=False)
  pairs = [socket.socketpair() for _ in range(2)]
  try:
    sent = {0: _hdr(3, 17, 1.5), 1: _hdr(3, 17, 2.5)}
    for n, (rd, wr) in enumerate(pairs):
      wr.sendall(sent[n] + b"NEXT")
      sock = types.SimpleNamespace(boardN=n, socket=rd)
      assert TMH.updateClientDataProcResults(array, sock, 99) == RunModes.ACTIVE
      assert bytes(array[n].dprocmsg) == sent[n]
      assert rd.recv(16) == b"NEXT"
    ((buf, off),) = array.written
    assert off == 0 and len(buf) == 2 * CLIENT_DATA_PROC_RESULTS_SIZE
    got = [DATAProcResultHeaderMsg_t.from_buffer_copy(buf, n * CLIENT_DATA_PROC_RESULTS_SIZE) for n in range(2)]
    assert [(h.stamp_flags, h.stamp_loop_idx, h.stamp_count, h.f[0], h.f[9]) for h in got] \
        == [(DPROC_STAMP_FLAG_SET, 3, 17, 1.5, -1.0), (DPROC_STAMP_FLAG_SET, 3, 17, 2.5, -1.0)]
  finally:
    for a, b in pairs:
      a.close(); b.close()


def test_unstamped_result_reads_flags_zero():
  """What every result from an unstamped command, or from an older client, looks like."""
  h = DATAProcResultHeaderMsg_t.from_buffer_copy(_hdr(0, 0, stamped=False))
  assert h.stamp_flags == 0
  assert "stamp_flags: 0" in str(h) and "stamped" not in str(h)
  assert "stamped" in str(DATAProcResultHeaderMsg_t.from_buffer_copy(_hdr(1, 1)))


# --- stamp_loop with board data ops 6 / 7 (they write steering_loc) ----------------

def _sync(name, stamp_loop=None, clear_user_flag_after=None, **attrs):
  sync = object.__new__(models.Sync)        # the attributes the refusals read, nothing more
  sync.name, sync.stamp_loop, sync.clear_user_flag_after = name, stamp_loop, clear_user_flag_after
  sync.__dict__.update(attrs)
  return sync


@pytest.fixture
def built(monkeypatch):
  """GLOBAL as the backend has it after beginSyncCmd: the stamped sync is the latest."""
  from histotripsy.backend.ArrayServerHandler import BufferCmdStructMsgs as B
  stamped = _sync("interrog", stamp_loop="locs")
  plain = _sync("treat")
  state = types.SimpleNamespace(latest=stamped)
  cmdlist = types.SimpleNamespace(getLatestCommandByType=lambda typ: state.latest)
  monkeypatch.setattr(GLOBAL, "CMDLIST", cmdlist, raising=False)
  monkeypatch.setattr(GLOBAL, "ARRAY", types.SimpleNamespace(modified_sync=None), raising=False)
  return B, state, stamped, plain


@pytest.mark.parametrize("ops", [[6], [7], [3, 6], 7])
def test_ops_6_7_refused_in_a_stamped_command(built, ops):
  B, state, stamped, plain = built
  with pytest.raises(CommandValidationError, match=r"steering_loc.*stamp_loop='locs'"):
    B._refuseStampedLocOps(ops if isinstance(ops, list) else [ops])


def test_ops_6_7_refused_when_the_stamped_command_is_modified(built):
  B, state, stamped, plain = built
  state.latest = plain                          # a later command is the latest built...
  B._refuseStampedLocOps([6])                   # ...and has no stamp: fine
  stamped.modifying = True                      # modifySyncCmd of the stamped one
  GLOBAL.ARRAY.modified_sync = stamped
  with pytest.raises(CommandValidationError, match="'interrog'"):
    B._refuseStampedLocOps([7])


@pytest.mark.parametrize("left", ["rendezvous", "finished_modify"])
def test_ops_6_7_refused_after_a_pause_or_finished_modify(built, left):
  """modified_sync outlives its modify: a pause / modifyLoop leaves a _PauseRendezvous, and
  a finished modify its Sync with modifying False, until exitSyncCmd. The latest sync decides."""
  from histotripsy.backend.ArrayServerHandler.InteractiveCmdMsgs import _PauseRendezvous
  B, state, stamped, plain = built
  GLOBAL.ARRAY.modified_sync = _PauseRendezvous(None) if left == "rendezvous" else _sync("old", modifying=False)
  with pytest.raises(CommandValidationError, match="'interrog'"):
    B._refuseStampedLocOps([6])


@pytest.mark.parametrize("kw", [{"stamp_loop": "locs"}, {"clear_user_flag_after": 3},
                                {"stamp_loop": "locs", "clear_user_flag_after": 0}])
def test_clear_all_modify_refused_on_a_sync_the_boards_would_lose_settings_of(kw):
  """clear_all memsets the boards' SYNCCommand_t (client initSyncCmdVars_f)."""
  sync = _sync("interrog", _onBackend=True, **kw)
  with pytest.raises(CommandValidationError, match="clear_all=1.*" + sorted(kw)[-1]):
    sync.modifyCmd(clear_all=1)
  assert not getattr(sync, "modifying", False)


def test_clear_all_modify_of_a_plain_sync_is_not_refused_here():
  sync = _sync("treat", _onBackend=True)
  with pytest.raises(Exception) as e:     # gets past the refusal, then needs an array
    sync.modifyCmd(clear_all=1)
  assert "clear_all=1" not in str(e.value)


def test_other_ops_and_unstamped_commands_pass(built):
  B, state, stamped, plain = built
  B._refuseStampedLocOps([0, 3, 8])
  state.latest = plain
  B._refuseStampedLocOps([6, 7])


def test_refusal_runs_before_anything_is_sent(built, monkeypatch):
  """Through bufferRCVSettings itself: raised at the board_data_ops keyword, nothing sent."""
  B, state, stamped, plain = built
  sent = []
  monkeypatch.setattr(B, "sendReply", lambda *a, **k: sent.append(a))
  with pytest.raises(CommandValidationError, match="board_data_ops"):
    B.bufferRCVSettings(None, B.FMSG_t(), {"board_data_ops": [6]})
  assert not sent

