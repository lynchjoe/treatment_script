# Brief: landing the uncommitted sukesChip changes (steering partitions, one-shot clear, stamps)

Background for a session that will commit the changes sitting uncommitted in
`~/research/sukesChip`. Written 2026-12-10 by the session that made and used them for the
motion-compensation experiment in `~/research/treatment_script`. It says why the changes exist,
what state they are in, what has and has not been checked, and where the detail is.

## 1. Why these changes exist

The experiment treats a gel phantom that a robot arm moves through a breathing path. Every 10 ms
the array fires a low-amplitude interrogation pulse, each board compares the echo with K stored
reference echoes (VPETS), and the host decides whether to fire the next treatment pulse and at
which of K pre-uploaded copies of the treatment cube. That loop needed three things the array
could not do reliably:

| | Feature | What the loop uses it for |
|---|---|---|
| **A** | **Steering partitions made real.** The steering table is cut into K equal blocks; a resume picks which block a `loc='<loop>'` fire reads. | One block per reference: the host steers to the cube shifted to where the phantom is. |
| **B** | **One-shot flag clear.** `beginSyncCmd(clear_user_flag_after=n)` zeroes user flag *n* on the board after that command fires; a resume the board already counted no longer re-applies its flag write. | A FIRE decision applies to exactly one pulse, even when the backend replays an old resume after a timeout. Without it a replay could fire a pulse the host never decided on and never counted. |
| **C** | **Result stamps.** `beginSyncCmd(stamp_loop='<loop>')` writes the loop index and a per-board counter into each data-proc result header. | The host knows which pulse each board's result belongs to, so dose counts per location are exact and a mismatch is detected, not assumed away. |

A existed as an API with TODOs (`mem_idx0` ignored, timing bounds computed over partition 0
only, bad indices silently reset). B and C are new. Each touches host, backend and the C client.

**The full map of the diff is `VPETS_motion_comp/docs/sukesChip_changes.md`** (382 lines): what
was wrong before and what changed, file by file, with the wire layout, the host-side ordering
rule, the impact on other users of sukesChip, and a suggested reading order. Read it before the
diff. Two things in it are out of date:

- Its section 7 says "Nothing has run on boards". Everything in section 3 below ran after it was
  written.
- It counts the host diff as +656 lines; it is +687 now. About 30 lines changed after the map was
  written and are not described in it.

## 2. What is where, right now

| | State |
|---|---|
| Host changes | **Staged, not committed**, in `~/research/sukesChip`, branch `array-code-speedups-ai`, on `fd36150`. 21 files, +687 / -102. |
| Client changes (C) | **Staged, not committed**, in the submodule `~/research/sukesChip/histotripsy/client`, branch `ai-changes`, on `2b52b87`. 9 headers, +234 / -34. |
| Worktree | `~/research/sukesChip-partitions` was removed on 2026-12-10 at Joseph's request, after checking every changed file (host and client) was byte-identical to the staged copy. The branch `vpets-motion-partitions` still exists in the main repo and points at `fd36150`; it has no commits of its own. |
| Commits for this work | None, anywhere. The staged files are the only copy. |

```bash
git -C ~/research/sukesChip diff --cached                      # host
git -C ~/research/sukesChip/histotripsy/client diff --cached   # client
```

Also in that checkout, and **not** part of this work:

- It is 3 commits behind `origin/array-code-speedups-ai` (`6c04737` data-buffer shape in
  `onBulkSave`, `83524aa` HV supply load check in `estimate()`, `f36dfcd` LED-colour enums). Those
  commits change five files that are also staged here: `arrayServer.py`, `models.py`,
  `wire_check.py`, `dataProcessor.py` and `docs/_source/server.rst`. Expect to resolve that before
  or while landing.
- `histotripsy/examples/01_fire_one_focus.py` has a 3-line unstaged edit of unknown origin.
- The `claude-docs` submodule is checked out at a different commit than the one recorded, and is
  9 behind its own remote.
- Ten stashes, none from this work.

Because nothing is committed, any `git stash`, `checkout`, `reset` or pull that touches the
staged files puts the only copy at risk. Committing (or at least `git diff --cached > patch`)
first is the safe order.

The Python environment the experiment uses (`~/.venvs/vpets_in_vitro`) imports `histotripsy`
from this checkout, so this staged tree is the code that produced the data of 2026-12-06.

## 3. What has been checked on hardware

Liver array (34 boards), with the changed client. Records are under
`/Volumes/T7/VPETS_motion/` (external drive; may not be mounted).

| Date | Check | Feature | Result | Record |
|---|---|---|---|---|
| 5 Dec | `tools/diagnostics/steering_partition_check.py`, cold | A | **reports FAIL (4 sections)**, and the failures listed are boards 7 and 17 reading back (0, 0, 0) on every pulse (48 wrong board-pulses = 2 boards x 24 pulses in the `mem_idx0` section); see the note below | `checkout/05Dec26/steering_partition_check_1530.log` |
| 5 Dec | one-shot clear probe, cold | B | confirmed | `checkout/05Dec26/hw_oneshot_153107.json` |
| 5 Dec | closed loop, partition and live-offset variants, cold | A, C | ran | `checkout/05Dec26/hw_loop_*.h5` |
| 6 Dec | one-shot clear probe, cold | B | every board cleared the flag, 20 of 20 trials | `checkout/06Dec26/hw_oneshot_142134.json` |
| 6 Dec | partition stepping test, 8 partitions, 2 cold and 3 hot runs at 35 MPa | A | 2400 of 2400 pulses at the scheduled row by board readback, 23 of 23 partition switches correct, every run | `checkout/06Dec26/hw_partition_fire_*.json` |
| 6 Dec | closed loop at 100 Hz, cold | A, B, C | 5600 frames, stamps correct on every frame, no board fired on a withheld frame, readback correct on 1342 of 1342 fired frames | `checkout/06Dec26/hw_loop_partition_154904.h5` |
| 6 Dec | four treatments, hot, 11,791 pulses each, 12,000 to 74,000 frames | A, B, C | 0 faults, 0 stamp mismatches, 0 suspect pulses in all four | `06Dec26/treat_site{2,3,4,5}_*.h5` |

What that does and does not establish:

- The stamp counter and index matched the host's on every frame of every run, and the dose
  counted by the host matched the plan.
- **No replay was ever observed**, so the "counted resume skips its flag write" half of B has
  only been exercised by the C harness and the probe, never by a real backend timeout mid-run.
- `mem_idx0` other than 0 ran on boards only in the 5 Dec diagnostic (its `mem_idx0` section),
  not in any closed-loop or treatment run, which all used 0.
- **The accepted diagnostic currently prints FAIL on the liver array.** As far as the log shows,
  that is only because boards 7 and 17 return no steering location (dead or masked receivers),
  not because a board steered to the wrong row. I have not re-read the whole log to rule out
  another cause. The tool probably needs to list such boards without counting them, as the
  experiment's own readback checks do; decide that before it lands.
- Only the liver array. Nothing ran on the ICH array.
- I can't tell from here which client build the boards are running today.

Things found on the bench that bear on the changes:

- **A live steering offset on the resume combined with `fireAt(pressure=)` is refused**, so the
  experiment used partitions for every pressure-based run. I did not chase whether that refusal
  is intended; `VPETS_motion_comp/treat.py` just restricts pressure firing to the partition
  variant.
- Board 7 returns no steering location in the readback and board 17 has every receiver masked;
  both are properties of the array, not of these changes.
- The known stall at `connectToFpgas` occurred twice; killing and relaunching cleared it.

## 4. Checks that live outside sukesChip

Joseph did not want new test files or harnesses in the sukesChip repo, so they are in
`VPETS_motion_comp/sukeschip_checks/` (its README has the commands):

- `partition_harness.c`: compiles against the client headers; partition reads with `mem_idx0` 0
  and 5, a switch every frame, wrap, withheld iterations, stamp index and counter, the one-shot
  clear, header offsets.
- `test_steering_partitions.py`, `test_clear_user_flag_after.py`, `test_dproc_stamp.py`: host
  checks (70 passed when last run against the worktree).
- `hil_fakeboard_partition_resume.py`: needs loopback aliases this Mac does not have; not run.

Inside sukesChip, the staged diff edits existing tests and goldens only, plus one accepted new
file, `tools/diagnostics/steering_partition_check.py`. The sukesChip host suite at the time gave
1007 passed and 4 failed, the 4 failures pre-existing (LED-colour enum sync,
`test_pressure_plugin_deploy.py`).

## 5. What Joseph said about landing them

His words from the review on 2026-12-05, as I recorded them. He has since said he wants to change
some other things in the same pass, so treat these as his earlier position and ask him:

- No new test files or harnesses in sukesChip ("I don't want them bloating this repo").
- Comments and docstrings must be general to sukesChip, with no reference to this experiment:
  other lab members and their agents have no context for it.
- One commit and push per feature (A, then B, then C), so others can parse the changes.
  `sukesChip_changes.md` sections 2, 3 and 4 list the files per feature; several files
  (`models.py`, `commands.py`, `constants.py`, `structure_defs.h`,
  `program_execution_handler.h`, `enet_message_handler_funcs.h`) carry more than one feature and
  will need splitting by hunk.
- The client is a submodule: its commits come first, then the host commit that moves the pointer.

## 6. How the experiment uses the API (worked examples)

- `VPETS_motion/funcs/treat.py`, `build_treatment`: the smallest complete use of all three in one
  command tree (interrogation with `stamp_loop`, hold for the resume, `if FIRE` fire with
  `clear_user_flag_after`, else idle), with the partition carried on the resume.
- `VPETS_motion/bench/oneshot_check.py`: how the flag clear is read back through branches, since
  nothing reads a user flag directly.
- `VPETS_motion/bench/partition_rehearsal.py` and `VPETS_motion_comp/hw_partition_fire.py`: how
  the fired table row is read back per board.
- `VPETS_motion_comp/docs/session_06Dec26.md`: what was run on 6 Dec and where each file is.
- `VPETS_motion_comp/docs/hardware_tests.md`: the bench plan the checks in section 3 followed.

`VPETS_motion/` is the current code; `VPETS_motion_comp/` is the code that ran on 6 Dec and is
kept as that record. Both depend on the staged API exactly as it is, so a rename or a signature
change while landing breaks them until they are updated.
