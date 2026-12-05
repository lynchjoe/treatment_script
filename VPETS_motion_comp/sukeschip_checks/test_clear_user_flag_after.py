"""beginSyncCmd(clear_user_flag_after=n): the begin message carries the flag, and nothing else moves.

The board side (the flag zeroed on the boundary pass that leaves the fired command, before
the walk evaluates the next beginIf; a counted resume not re-applying its user flag) is
partition_harness.c (this directory) steps 12-13.
"""
import ctypes
import types

import pytest

import histotripsy.backend.CommandGeneratorsAndModifiers as CGM
from histotripsy.utils.clientObjects.constants import CLEAR_USER_FLAG_AFTER_FIRE_SET, USER_FLAG_DEMO_BASE
from histotripsy.utils.clientObjects.enums import RunModes
from histotripsy.utils.clientObjects.structures import BEGINSyncCmdMsg_t
from histotripsy.utils.domain.commands import BlockBuilderMixin
from histotripsy.utils.domain.errors import CommandValidationError


def _begin(**kw) -> BEGINSyncCmdMsg_t:
  """The BEGINSyncCmdMsg_t a backend Sync sends for these keywords."""
  sent = []

  def trySendMsgToAllBoards(fmsg, *a, **k):
    sent.append(bytes(fmsg))
    return RunModes.ACTIVE

  array = types.SimpleNamespace(trySendMsgToAllBoards=trySendMsgToAllBoards)
  parent = types.SimpleNamespace(array=array)
  cmdlist = types.SimpleNamespace(cmdlist=[], refuseTakenName=lambda *a: None)
  CGM.SyncPrivate(parent, cmdlist, name="treat", **kw)
  (raw,) = sent
  return BEGINSyncCmdMsg_t.from_buffer_copy(raw)


def test_without_the_option_the_message_is_unchanged():
  assert bytes(_begin()) == bytes(_begin(clear_user_flag_after=None))
  assert list(_begin().u32) == [0, 0, 0, 0]


@pytest.mark.parametrize("flag", [0, 7, USER_FLAG_DEMO_BASE + 1, 255])
def test_flag_rides_u32_0_with_the_set_bit(flag):
  m, plain = _begin(clear_user_flag_after=flag), _begin()
  assert m.u32[0] == CLEAR_USER_FLAG_AFTER_FIRE_SET | flag
  # byte 24 onwards is u32[0]; everything before it is as without the option
  off = BEGINSyncCmdMsg_t.u32.offset
  assert off == 24 and bytes(m)[:off] == bytes(plain)[:off] and list(m.u32[1:]) == [0, 0, 0]


@pytest.mark.parametrize("bad", [-1, 256, 1.0, "201", True])
def test_bad_flag_refused(bad):
  with pytest.raises(CommandValidationError, match="clear_user_flag_after"):
    _begin(clear_user_flag_after=bad)


def test_builder_passes_it_through():
  got = {}

  class B(BlockBuilderMixin):
    def _beginSync(self, kw):
      got.update(kw)

  B().beginSyncCmd("treat", clear_user_flag_after=USER_FLAG_DEMO_BASE + 1)
  assert got == {"name": "treat", "clear_user_flag_after": USER_FLAG_DEMO_BASE + 1}
  got.clear()
  B().beginSyncCmd("treat")
  assert "clear_user_flag_after" not in got


def test_mirrors_the_client_constant():
  import os
  import pathlib
  import re
  src = (pathlib.Path(os.environ["SUKESCHIP"]) / "histotripsy/client/defined_vals_and_macros.h").read_text()
  assert int(re.search(r"#define CLEAR_USER_FLAG_AFTER_FIRE_SET\s+\(\s*(0x[0-9A-Fa-f]+)\s*\)", src).group(1), 16) \
      == CLEAR_USER_FLAG_AFTER_FIRE_SET
  assert ctypes.sizeof(BEGINSyncCmdMsg_t) <= 64
