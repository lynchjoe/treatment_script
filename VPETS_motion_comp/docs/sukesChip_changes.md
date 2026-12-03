# sukesChip changes for VPETS_motion_comp: a map before the diff

What is staged (uncommitted) on `~/research/sukesChip`, branch `array-code-speedups-ai`,
copied from the worktree `~/research/sukesChip-partitions` (branch `vpets-motion-partitions`).
Base commit for both: `fd36150`, client `2b52b87`.

```bash
git -C ~/research/sukesChip diff --cached                      # host: 32 files, +2022 / -124
git -C ~/research/sukesChip/histotripsy/client diff --cached   # client (C): 9 files, +217 / -33
```

About 60 % of the host lines are tests and the native harness. The production change is
roughly 400 host lines and 217 client lines.

---

## 1. The mental model

The closed loop in `VPETS_motion_comp` needs three things from the array that it could not
do before. Each is one feature, and each touches all three layers:

| Feature | One sentence | Why the experiment needs it |
|---|---|---|
| **A. Steering partitions** (made real) | The uploaded steering table is cut into K equal blocks; a resume picks which block a `loc='<loop>'` fire reads from. | K references ↔ K target positions: the host steers the treatment to the cube of whichever reference matched. |
| **B. One-shot flag clear** | `beginSyncCmd(clear_user_flag_after=n)` zeroes user flag *n* on the board right after that command fires. | A FIRE decision applies to exactly one pulse, even if the backend replays an old resume. |
| **C. Result stamps** | `beginSyncCmd(stamp_loop='<loop>')` writes the loop's index and a per-board counter into each data-proc result header. | The host can see where the boards' loop is, and can tell which pulse each board's result came from. |

Feature A existed as an API (`setSteeringLocPartitionParams`, `steerToPartition`) with TODOs:
`mem_idx0` was ignored, nothing bounded the timing over other partitions, and bad
indices were silently reset. B and C are new.

Two terms used throughout:

- **Resume**: the host's reply to a board that is *holding* on a sync command
  (`allow_bg_rcv_ops=0`). It can carry user-flag writes and a partition switch, and it releases the hold.
- **Replay**: when the backend times out waiting for the array (≥ 2 s on the client), it
  re-sends the last resume it sent (`pending_resume_msg`). A board that already counted that
  resume sees it a second time.

```mermaid
flowchart TB
  classDef api fill:#e8f1fb,stroke:#4a7ab5,color:#1d3557
  classDef be fill:#eef7ee,stroke:#4f8a4f,color:#1f3d1f
  classDef cl fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a

  subgraph FA["A · steering partitions"]
    direction LR
    A1["<b>host</b><br/>arrayServer.py<br/>models.py · feedback.py"]:::api
    A2["<b>backend</b><br/>ArrayAndSocketDefs…py<br/>PhaseLocDataOpMsgs.py<br/>InteractiveCmdMsgs.py"]:::be
    A3["<b>client</b><br/>tx_funcs.h<br/>control_struct_*.h<br/>enet_message_handler_funcs.h"]:::cl
    A1 --> A2 --> A3
  end

  subgraph FB["B · one-shot flag clear"]
    direction LR
    B1["<b>host</b><br/>commands.py · models.py<br/>constants.py"]:::api
    B2["<b>backend</b><br/>(passes through)"]:::be
    B3["<b>client</b><br/>program_execution_handler.h<br/>enet_message_handler_funcs.h<br/>structure_defs.h"]:::cl
    B1 --> B2 --> B3
  end

  subgraph FC["C · result stamps"]
    direction LR
    C1["<b>host</b><br/>commands.py · models.py<br/>constants.py · structures.py"]:::api
    C2["<b>backend</b><br/>(forwards by sizeof)"]:::be
    C3["<b>client</b><br/>program_execution_handler.h<br/>rcv_funcs.h · structure_defs.h"]:::cl
    C1 --> C2 --> C3
  end

  FA ~~~ FB ~~~ FC
```

---

## 2. Feature A: steering partitions

### What a partitioned table looks like

One table is uploaded (`uploadSteeringLocs`). Partitions are a *view* on it:

```mermaid
flowchart LR
  classDef pre fill:#f2f2f2,stroke:#999,color:#444
  classDef p fill:#e8f1fb,stroke:#4a7ab5,color:#1d3557
  classDef act fill:#4a7ab5,stroke:#1d3557,color:#ffffff

  R0["rows 0 … mem_idx0-1<br/>(e.g. registration clouds)"]:::pre
  P0["partition 0<br/>N rows"]:::p
  P1["partition 1<br/>N rows"]:::act
  P2["…"]:::p
  PK["partition K-1<br/>N rows"]:::p
  R0 --- P0 --- P1 --- P2 --- PK
```

A `fireAt(loc='<loop>')` reads:

```
row = loop.current_idx  +  mem_idx0  +  active_partition * N
      └ location WITHIN  └ base        └ which block (set by the resume)
        a partition
```

The loop counter never changes on a switch; only the offset does. So a loop steering from
a partitioned table must have `endVal == N`, or it reads into the next block.

### What was wrong before, and what the change does

| Before | After | Where |
|---|---|---|
| `mem_idx0` sent but never used (TODO). | Offset = `mem_idx0 + p·N`, in setup and on every switch. | `tx_funcs.h` `setSteeringLocPartitionSizes_f`; `enet_message_handler_funcs.h` `setActiveSteeringPartition_f` |
| Timing bounds (`max_t_nuc`, phase-delay range, slot gap check) computed over rows `0..endVal` only. A switch to partition 3 could fire rows the command was never sized for. | Bounds taken over **every** partition's rows (`steeringRowOffset_f(k)` for all k). | `control_struct_generators.h`, `control_struct_modifiers.h`, `tx_funcs.h` |
| Out-of-range partition index: board silently reset to partition 0 and exited, unexplained. | Fatal `ERR_ILLEGAL_SET_FOCAL_LOCATION_PARTITION_VALUES`, active partition unchanged; host refuses first. | client `setActiveSteeringPartition_f`; host `feedback.steerToPartition`, `InteractiveCmdMsgs` |
| A client keeps its partitions for its whole process life, across host sessions. | Every connect clears them. | `Array.clearSteeringPartitionsOnConnect` |
| `num_partitions=1, locs=0` (the "no partitions" default) rejected by the client. | Treated as **clear**; sent as 0/0. | `PhaseLocDataOpMsgs.setSteeringPartition` |
| `setActiveSteeringPartition` with a bad index: ERROR reply + DISCONNECT. | `CommandValidationError` (catchable), no disconnect. | `InteractiveCmdMsgs.py` |
| No limit on partition-past-end, loop-past-partition, or late changes. | The ordering rule and the bounds checks below. | `PhaseLocDataOpMsgs.py`, `models.py` |

### The ordering rule (new, host side)

Because the client sizes a command's timing **when it is built**, the host now tracks what has
been built (`Array.loopSteeredFires`) and refuses anything that would invalidate it:

```mermaid
sequenceDiagram
  autonumber
  participant S as Script
  participant BE as Backend (host checks)
  participant BD as Boards (client)

  S->>BE: connectToFpgas()
  BE->>BD: clear partitions (0/0)
  Note over BE,BD: every session starts unpartitioned
  S->>BE: uploadSteeringLocs(K·N + mem_idx0 rows)
  BE->>BD: table
  S->>BE: setSteeringLocPartitionParams(K, N, mem_idx0)
  Note over BE: refuses if rows past the table,<br/>or a built fire doesn't cover the new rows
  BE->>BD: partitions
  S->>BE: build program, fireAt(loc=loop), loop endVal = N
  Note over BE: refuses endVal > N,<br/>records the fire and the rows it covers
  BE->>BD: commands (bounds over all K partitions)
  S->>BE: executeCommand
  loop every frame
    BD-->>S: data-proc result (via backend)
    S->>BD: resume + steerToPartition(p)
    Note over BD: switch applies to the next command armed
  end
```

Refused in that flow (all `CommandValidationError`, nothing sent):
upload shorter than the partitions span · partitions spanning past the uploaded table ·
`active_part` or `steerToPartition` index ≥ K · a loop with `endVal > N` used in
`fireAt(loc=)` or `ctfromidx=` · `modifyLoopCmd` raising `endVal` past what a fire was built
with · changing partitions after building fires whose bounds don't cover the new rows.

---

## 3. Feature B: one-shot flag clear

### The problem it solves

The loop sets FIRE=1 on the resume for a frame it wants to treat. If a board's result is
late, the backend replays the **previous** resume. Before this change, the replay re-applied
its user-flag write, so a FIRE from frame *f-1* could fire again in frame *f*, at frame *f*'s
steering, with no host decision behind it.

### Two changes, both on the client

1. **Clear after fire**: `beginSyncCmd(clear_user_flag_after=n)` stores `0x100 | n` in the
   sync command. When the board leaves that command, before it evaluates the next
   `beginIf`, it zeroes `cond_vals[n]`.
2. **Don't re-apply from a counted resume**: if a resume's counter is ≤ the board's own,
   it still releases the hold, but its user-flag write is skipped. A board that *missed* the
   original still applies it, because for that board it is the original.

```mermaid
sequenceDiagram
  autonumber
  participant H as Host
  participant BE as Backend
  participant BD as Board

  Note over BD: frame f-1
  BD->>H: result f-1
  H->>BE: resume no.35 (FIRE=1)
  BE->>BD: resume no.35
  Note over BD: treat pulse fires
  Note over BD: clear_user_flag_after → FIRE=0
  Note over BD: frame f
  BD->>BE: result f (delayed)
  Note over BE: array timeout (≥ 2 s)
  BE->>BD: REPLAY resume no.35
  Note over BD: counter 35 ≤ 35: already counted<br/>release hold, skip flag write
  Note over BD: FIRE still 0 → idle, no pulse
```

Before the change, the last two steps were "FIRE=1 re-applied → treat pulse fires", with
nothing logged on the host.

The level flags other programs use (e.g. the plate demo's z) behave as before: re-applying a
value the board already holds was the only other effect, and that is what is skipped.

### Where

`structure_defs.h` (`SYNCCommand_t.clear_user_flag_after`), `control_struct_generators.h`
(decode from `BEGINSyncCmdMsg_t.u32[0]`), `program_execution_handler.h`
(`clearUserFlagAfterFire_f`, called in `syncCommandInterruptHandler_f`),
`enet_message_handler_funcs.h` (`already_counted` in `resumeMsgHandler_f`). Host: the kwarg in
`commands.py`, encoding and range check in `models.py`, constant in `constants.py`.

---

## 4. Feature C: result stamps

### What changes on the wire

`DATAProcResultHeaderMsg_t` grows from **60 to 68 bytes**. Two `uint32` fields are appended,
so every existing offset is unchanged:

```mermaid
flowchart LR
  classDef old fill:#f2f2f2,stroke:#999,color:#444
  classDef new fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a,stroke-width:2px

  H0["bytes 0-19<br/>header_case · host_data_ops ·<br/>exec_flags · steering_loc"]:::old
  H1["bytes 20-59<br/>f[0..9]<br/>(the K L2 distances)"]:::old
  H2["byte 60<br/>stamp_loop_idx"]:::new
  H3["byte 64<br/>stamp_count"]:::new
  H0 --- H1 --- H2 --- H3
```

### Meaning of the two fields

- **`stamp_loop_idx`**: the named loop's counter when the stamping command was *armed*, which is
  this iteration's value (already advanced, never the next one). It is the location
  *within* a partition. The treatment fire later in the same iteration reads row
  `stamp_loop_idx + mem_idx0 + p·N`.
- **`stamp_count`**: per board, 1 for the first stamped result of each `executeCommand`, +1 per
  stamped result after that. Every board walks the same tree, so **equal counts across boards
  mean the same pulse**. It is board-wide, so two stamping commands share one counter.

Both read 0 on a result from an unstamped command.

```mermaid
flowchart TB
  classDef cmd fill:#e8f1fb,stroke:#4a7ab5,color:#1d3557
  classDef dec fill:#ffffff,stroke:#555,color:#222
  classDef out fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a

  L["loop locs: current_idx = i"]:::cmd
  I["interrogation sync<br/>stamp_loop='locs'"]:::cmd
  S["header.stamp_loop_idx = i<br/>header.stamp_count = ++count"]:::out
  D{"FIRE?<br/>(set by the resume)"}:::dec
  T["treat sync<br/>fireAt(loc='locs') → row i + mem_idx0 + p·N"]:::cmd
  ID["idle sync"]:::cmd
  N["next iteration: i+1 (wraps at N)"]:::cmd

  L --> I --> S --> D
  D -- yes --> T --> N
  D -- no --> ID --> N
  N --> L
```

### Where

Client: `structure_defs.h` (header fields, `SYNCCommand_t.stamp_loop`/`stamp_loop_idx`,
`dproc_stamp_count`), `control_struct_generators.h` (resolve loop from `u32[1]`),
`program_execution_handler.h` (`stampDprocHeader_f`, capture at arm, reset in
`executeSpecifiedCommand_f`), `rcv_funcs.h` (second send site), `defined_vals_and_macros.h`
(`CLIENT_FEATURE_DPROC_STAMP = 0x02`). Host: `structures.py` (two fields), `constants.py`,
`commands.py`/`models.py` (kwarg, refuse if the client lacks the feature bit). The backend
already forwards results by `sizeof`, so it needed no change.

### 4b. Connect-time refusal of an old client

Because the header size changes for every data-proc result, a host with this change must not
talk to a board running the old client. The client already reports feature bits in its answer
to the staged-modify probe (`backend/StagedModify.py probe`, sent at the end of `setupArray`).
Now:

```mermaid
flowchart LR
  classDef ok fill:#eef7ee,stroke:#4f8a4f,color:#1f3d1f
  classDef bad fill:#fbe9e9,stroke:#b54a4a,color:#5a1d1d
  classDef step fill:#e8f1fb,stroke:#4a7ab5,color:#1d3557

  P["probe every board<br/>(0.3 s window)"]:::step
  F{"every board answered<br/>with DPROC_STAMP?"}:::step
  Y["isSetup = True<br/>connect succeeds"]:::ok
  N["ERROR reply naming the boards<br/>initialVars() closes sockets<br/>host exits: 'boardConfig.py &lt;array&gt; recompile'"]:::bad
  P --> F
  F -- yes --> Y
  F -- "no: old client, or no answer" --> N
```

Where: `dprocStampRefusal` and its call in `setupArray` (`ArrayAndSocketDefsAndSetupFunctions.py`);
`StagedModify.probe` now also keeps `array.clientFeaturesByBoard`, so the message can name
which board is old. The fake boards in `tests/fakeboard/board.py` now report the stamp bit by default.
`test_an_older_client_keeps_the_rendezvous` became `test_a_board_that_does_not_answer_the_probe_is_refused`.

---

## 5. What it impacts outside this experiment

```mermaid
flowchart LR
  classDef hi fill:#fbe9e9,stroke:#b54a4a,color:#5a1d1d
  classDef mid fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a
  classDef lo fill:#eef7ee,stroke:#4f8a4f,color:#1f3d1f

  X1["68-byte result header"]:::hi --> Y1["EVERY connect:<br/>an old client is refused,<br/>so redeploy host + client together"]:::hi
  X2["clear on connect"]:::mid --> Y2["any script relying on<br/>partitions left from an<br/>earlier session"]:::mid
  X3["bad partition index fatal"]:::mid --> Y3["examples/11_feedback.py,<br/>anything calling<br/>steerToPartition"]:::mid
  X4["counted resume skips<br/>flag write"]:::lo --> Y4["programs using user flags<br/>through replays: level<br/>flags unchanged"]:::lo
  X5["new kwargs default None"]:::lo --> Y5["existing programs:<br/>byte-identical messages"]:::lo
```

| Change | Who is affected | Risk |
|---|---|---|
| Header 60 → 68 bytes | Every program that uses data processing (VPETS, cavitation detection, any `onDataProcRes`), not only stamped ones. | **High until both sides are redeployed**, but no longer silent: `connectToFpgas` now refuses any board that lacks `CLIENT_FEATURE_DPROC_STAMP` or does not answer the feature probe (section 4b). Without that check, a new host would misread an old client's TCP results and drop its UDP ones. |
| Connect refused without the stamp feature, or without a probe answer | Every connect. A board that misses the 0.3 s probe window now fails the whole connect instead of falling back to the rendezvous for modifies, so that fallback is unreachable at connect. | Medium. A retry of the probe for silent boards before refusing is proposed, not built. |
| Partitions cleared on connect | Scripts that set partitions in one session and expected them in the next. | Low; previously undefined behaviour. |
| Out-of-range partition index fatal on the board; host raises `ValueError`/`CommandValidationError` first | `steerToPartition` callers; `setActiveSteeringPartition` callers (no longer disconnect). | Low; it used to misfire at partition 0. The `steering_partition_256_truncates` golden is removed because 256 is now refused. |
| Counted resume no longer re-applies its user flag | Anything using `RESUME_FLAGS_SET_USER_FLAG` through a timeout replay. | Low for level flags. `BREAK_LOOP_UNSET_FLAGS` on a counted replay is unchanged (pre-existing). |
| Timing bounds over all partitions | Partitioned programs only. | Commands may be built with longer slots (max over K partitions). Unpartitioned: one offset, 0, so identical. |
| `modifyLoopCmd` refuses a larger `endVal` while partitions are set | Partitioned programs that grow a steering loop at run time. | Low; the unpartitioned case is still sent unchecked (pre-existing). |
| `modifySyncCmd` with clear wipes `clear_user_flag_after` and `stamp_loop` | Programs that modify a sync built with them. | Open. The begin-message fields aren't re-sent; VPETS_motion_comp does not modify these syncs. |

---

## 6. Suggested reading order for the diff

1. **Client structs**: `structure_defs.h`, then `defined_vals_and_macros.h`. All the new state is here.
2. **Partition core**: `tx_funcs.h` (`steeringRowOffset*_f`, `setSteeringLocPartitionSizes_f`),
   then `enet_message_handler_funcs.h` `setActiveSteeringPartition_f`.
3. **Bounds over partitions**: `control_struct_modifiers.h` (`bufferTransducerFireCmd_f`),
   `control_struct_generators.h` (`txPdRangeOverLoop_f`, `txSlotsGapCheck_f`).
4. **One-shot**: `program_execution_handler.h` `clearUserFlagAfterFire_f` and its call site,
   then `resumeMsgHandler_f` `already_counted`.
5. **Stamp**: `stampDprocHeader_f`, its two call sites (`program_execution_handler.h`, `rcv_funcs.h`),
   the reset in `executeSpecifiedCommand_f`.
6. **Host mirror**: `constants.py`, `structures.py`, `commands.py` (docstrings carry the semantics),
   `models.py` (encoding + refusals), `feedback.py`, `arrayServer.py`.
7. **Backend checks**: `PhaseLocDataOpMsgs.py`, `InteractiveCmdMsgs.py`, `ArrayAndSocketDefsAndSetupFunctions.py`.
8. **Tests**: `tests/client_native/partition_harness.c` (runs the real C walk on macOS through
   `macos_shim/`), `test_steering_partitions.py`, `test_clear_user_flag_after.py`, `test_dproc_stamp.py`.
   `tools/diagnostics/steering_partition_check.py` is the cold bench check (array only, supply never connected).

## 7. Verified so far, and not

- Native harness passes, covering partition reads with `mem_idx0` 0 and 5, a switch every frame,
  wrap, withheld iterations, the stamp index and counter reset, and the one-shot clear.
- Host suite: 1114 passed, 108 failed. Of the failures, 104 are fake-board tests that need loopback
  aliases this Mac lacks, and 4 are known macOS baseline failures. The two new unit tests for the
  connect refusal pass.
- **Not run anywhere yet:** the four fake-board tests edited or added for the connect refusal
  (`test_a_board_that_does_not_answer_the_probe_is_refused`, `test_a_client_without_the_dproc_stamp_is_refused`,
  `test_hil_after_loop_scheduled_flush_reaches_the_boards`, `test_hil_after_loop_old_client_is_refused`).
  They need a machine with the 127.0.0.10x loopback aliases.
- **Nothing has run on boards.** The first hardware step is `steering_partition_check.py`
  (cold), then `VPETS_motion_comp/hw_oneshot.py` (cold), then `hw_loop.py`.
