# sukeschip_checks

Checks for the sukesChip changes this experiment needs (steering partitions, the one-shot
flag clear, the result stamp; see `../docs/sukesChip_changes.md`). They were written in
sukesChip and kept out of that repo at its owner's request. They test sukesChip code, not
this experiment's.

| File | What it checks |
|---|---|
| `partition_harness.c` (+ `macos_shim/`) | The real client C, compiled natively: partition offsets, the resume switch, bounds over every partition, the one-shot clear, the stamp. |
| `test_steering_partitions.py` | Host and backend side of the partitions: the FMSG, the refusals, the clear on connect. |
| `test_clear_user_flag_after.py` | `beginSyncCmd(clear_user_flag_after=)` encoding and refusals. |
| `test_dproc_stamp.py` | `beginSyncCmd(stamp_loop=)` encoding, the 60-byte header layout, the ops 6/7 and `clear_all` refusals. |
| `hil_fakeboard_partition_resume.py` | Fake boards: a stamped partition reaches every board, once per pulse. Extracted from sukesChip `tests/test_hil_fakeboard.py`. |

**Not collected by this repo's test run.** `pytest.ini` has `testpaths = tests`, and the
documented command passes `tests` explicitly. Run these only by hand, as below.

`SUKESCHIP` names the sukesChip checkout to test (default `~/research/sukesChip`).
`conftest.py` puts it first on `sys.path` and loads its `tests/conftest.py`. The Python
checks need Python 3.13+ with sukesChip's dependencies: `~/.venvs/sukesChip/bin/python`.

```bash
cd ~/research/treatment_script/VPETS_motion_comp/sukeschip_checks
export SUKESCHIP=~/research/sukesChip            # or ~/research/sukesChip-partitions

# host-side checks (no sockets)
~/.venvs/sukesChip/bin/python -m pytest -q test_steering_partitions.py test_clear_user_flag_after.py test_dproc_stamp.py

# fake boards: needs the loopback aliases 127.0.0.101.. (fails with Errno 49 on a Mac without them)
~/.venvs/sukesChip/bin/python -m pytest -q hil_fakeboard_partition_resume.py

# client harness, macOS
clang -O1 -w -Dtest_compile -include macos_shim/linuxshim.h -Imacos_shim \
  -I"$SUKESCHIP/histotripsy/client" partition_harness.c \
  -o /tmp/partition_harness -lm -pthread -Wl,-undefined,dynamic_lookup && /tmp/partition_harness

# client harness, Linux
gcc -O1 -Dtest_compile -I"$SUKESCHIP/histotripsy/client" partition_harness.c \
  -o /tmp/partition_harness -lm -pthread && /tmp/partition_harness
```

The harness prints `partition_harness: OK` and exits 0, or prints the first `FAIL:` and exits 1.
