# sukesChip changes for VPETS_motion_comp: a map before the diff

What is staged (uncommitted) on `~/research/sukesChip`, branch `array-code-speedups-ai`,
copied from the worktree `~/research/sukesChip-partitions` (branch `vpets-motion-partitions`).
Base commit for both: `fd36150`, client `2b52b87`.

```bash
git -C ~/research/sukesChip diff --cached                      # host: 21 files, +656 / -102
git -C ~/research/sukesChip/histotripsy/client diff --cached   # client (C): 9 files, +234 / -34
```

Of the host lines, ~250 are `tests/` and `tools/` (golden updates, changed cases in existing
tests, `tools/diagnostics/steering_partition_check.py`). The new tests and the native harness
are not in sukesChip: they live in `../sukeschip_checks/` (section 7).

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
    C1["<b>host</b><br/>commands.py · models.py<br/>constants.py · structures.py<br/>wire_check.py"]:::api
    C2["<b>backend</b><br/>BufferCmdStructMsgs.py<br/>(ops 6/7 check)"]:::be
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

The header stays **60 bytes**, so a board on the old client and a host on the old code see
exactly the bytes they always did. The stamp reuses two parts of the existing header:

```mermaid
flowchart LR
  classDef old fill:#f2f2f2,stroke:#999,color:#444
  classDef new fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a,stroke-width:2px

  H0["bytes 0-6<br/>header_case · subcase ·<br/>data type · host_data_ops ·<br/>exec_flags · accumulator_id"]:::old
  H1["byte 7<br/>stamp_flags<br/>(was blnk8, never written)"]:::new
  H2["bytes 8-19 · union<br/>steering_loc (x, y, z floats)<br/><b>or</b><br/>stamp_loop_idx @8 · stamp_count @12 ·<br/>stamp_reserved @16"]:::new
  H3["bytes 20-59<br/>f[0..9]<br/>(the K L2 distances)"]:::old
  H0 --- H1 --- H2 --- H3
```

- **`stamp_flags`** bit 0 (`DPROC_STAMP_FLAG_SET`) says which half of the union the bytes hold.
  Old clients never write byte 7, so it reads 0 from them.
- **What the stamp displaces.** At arm time every non-accumulator command copies its
  *commanded* location into the header's `steering_loc` (`program_execution_handler.h:1528`).
  Board data ops 6 and 7 then overwrite it with cavitation-detect counters
  (`data_processing_funcs.h:1537`, `:1573`). The stamp is written last, at send time, so **a
  stamped result's realtime header no longer carries the commanded location.** The steered
  location per pulse is still saved where the .h5 files get it: the bulk preamble
  (`BULKPulsePreamble_t`, `rcv_funcs.h:144`). Accumulator records carry it too when built with
  `include_current_steering_loc_in_result_msg`.
- **Only opt-in commands change.** Without `stamp_loop=`, the header is filled exactly as
  before, so every existing program and every reader of the header's `steering_loc` (the pig
  resp-gating host and the gamepad demo, both ops 6/7) is untouched.
- **Python**: the union is anonymous in ctypes (`_DprocLocOrStamp` in `structures.py`), so
  `.steering_loc`, `.stamp_loop_idx`, `.stamp_count` and `.stamp_flags` all resolve on the
  header object.

### Meaning of the two fields

- **`stamp_loop_idx`**: the named loop's counter when the stamping command was *armed*, which is
  this iteration's value (already advanced, never the next one). It is the location
  *within* a partition. The treatment fire later in the same iteration reads row
  `stamp_loop_idx + mem_idx0 + p·N`.
- **`stamp_count`**: per board, 1 for the first stamped result of each `executeCommand`, +1 per
  stamped result after that. Every board walks the same tree, so **equal counts across boards
  mean the same pulse**. It is board-wide, so two stamping commands share one counter.

On a result from an unstamped command, `stamp_flags` is 0 and the union holds `steering_loc`: check the flag before reading the stamp.

```mermaid
flowchart TB
  classDef cmd fill:#e8f1fb,stroke:#4a7ab5,color:#1d3557
  classDef dec fill:#ffffff,stroke:#555,color:#222
  classDef out fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a

  L["loop locs: current_idx = i"]:::cmd
  I["interrogation sync<br/>stamp_loop='locs'"]:::cmd
  S["header.stamp_flags = 1<br/>header.stamp_loop_idx = i<br/>header.stamp_count = ++count"]:::out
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

Client: `structure_defs.h` (the union, `stamp_flags`, `SYNCCommand_t.stamp_loop`/`stamp_loop_idx`,
`dproc_stamp_count`), `control_struct_generators.h` (resolve the loop from `u32[1]`),
`program_execution_handler.h` (`stampDprocHeader_f`, capture at arm, reset in
`executeSpecifiedCommand_f`), `rcv_funcs.h` (second send site), `defined_vals_and_macros.h`
(`CLIENT_FEATURE_DPROC_STAMP = 0x02`, `DPROC_STAMP_FLAG_SET = 0x01`). Host: `structures.py`
(the ctypes union), `constants.py`, `wire_check.py`, `commands.py`/`models.py` (kwarg; refuse if
any board lacks the feature bit). The backend forwards results by `sizeof`, unchanged.

### 4b. Guards around the stamp

| Situation | What happens | Where |
|---|---|---|
| A board's client predates the stamp | `beginSyncCmd(stamp_loop=)` is refused at build (`CLIENT_FEATURE_DPROC_STAMP` missing from the feature bits the boards report at connect). Nothing else is refused: unstamped programs run on old clients as before. | `models.py` `_sendBegin` |
| Stamp and board data op 6 or 7 in one command | Refused at build: both would write bytes 8-19. Checked on the sync the ops attach to (an open modify, else the latest sync), including after a pause or a finished modify. If they meet on a board anyway, the client sends that result unstamped. | `BufferCmdStructMsgs.bufferRCVSettings`; client `stampDprocHeader_f` |
| `modifySyncCmd(clear_all=1)` on a sync built with `stamp_loop` or `clear_user_flag_after` | Refused before anything is sent: the client's clear memsets `SYNCCommand_t`, which would drop both on the boards while the host still believes them set. | `models.py` `modifyCmd` |

---

## 5. What it impacts outside this experiment

```mermaid
flowchart LR
  classDef hi fill:#fbe9e9,stroke:#b54a4a,color:#5a1d1d
  classDef mid fill:#fdf3e6,stroke:#c07a2c,color:#4a2c0a
  classDef lo fill:#eef7ee,stroke:#4f8a4f,color:#1f3d1f

  X1["stamp in the 60-byte header<br/>(opt-in)"]:::lo --> Y1["only stamp_loop= commands:<br/>realtime header loses the<br/>commanded location"]:::lo
  X2["clear on connect"]:::mid --> Y2["any script relying on<br/>partitions left from an<br/>earlier session"]:::mid
  X3["bad partition index fatal"]:::mid --> Y3["examples/11_feedback.py,<br/>anything calling<br/>steerToPartition"]:::mid
  X4["counted resume skips<br/>flag write"]:::lo --> Y4["programs using user flags<br/>through replays: level<br/>flags unchanged"]:::lo
  X5["new kwargs default None"]:::lo --> Y5["existing programs:<br/>byte-identical messages"]:::lo
```

| Change | Who is affected | Risk |
|---|---|---|
| Stamp overlaid on the header's `steering_loc` | Only commands built with `stamp_loop=`. Header size, offsets and every unstamped program are unchanged, so old clients and other lab members' arrays need no redeploy. | Low. A stamped result's realtime header lacks the commanded location; the bulk preamble (what .h5 files save) still has it. |
| Partitions cleared on connect | Scripts that set partitions in one session and expected them in the next. | Low; previously undefined behaviour. |
| Out-of-range partition index fatal on the board; host raises `ValueError`/`CommandValidationError` first | `steerToPartition` callers; `setActiveSteeringPartition` callers (no longer disconnect). | Low; it used to misfire at partition 0. The `steering_partition_256_truncates` golden is removed because 256 is now refused. |
| Counted resume no longer re-applies its user flag | Anything using `RESUME_FLAGS_SET_USER_FLAG` through a timeout replay. | Low for level flags. `BREAK_LOOP_UNSET_FLAGS` on a counted replay is unchanged (pre-existing). |
| Timing bounds over all partitions | Partitioned programs only. | Commands may be built with longer slots (max over K partitions). Unpartitioned: one offset, 0, so identical. |
| `modifyLoopCmd` refuses a larger `endVal` while partitions are set | Partitioned programs that grow a steering loop at run time. | Low; the unpartitioned case is still sent unchecked (pre-existing). |
| `modifySyncCmd(clear_all=1)` refused on a sync built with `clear_user_flag_after` or `stamp_loop` | Programs that full-clear-modify such a sync (none today). | Low. Without the refusal the boards would silently lose both. The UDP fast modify does not touch them and is still allowed by the client, but the host refusal covers every `clear_all`. |

---

## 6. Suggested reading order for the diff

Per feature: client structs, then client behaviour, then host, then backend.

**A. Steering partitions**
1. Client structs: `structure_defs.h` (`partitioned_focal_locations_base_idx`).
2. Client behaviour: `tx_funcs.h` (`steeringRowOffset*_f`, `setSteeringLocPartitionSizes_f`),
   `enet_message_handler_funcs.h` (`setActiveSteeringPartition_f`), `control_struct_modifiers.h`
   (`bufferTransducerFireCmd_f`), `control_struct_generators.h` (`txPdRangeOverLoop_f`, `txSlotsGapCheck_f`).
3. Host: `arrayServer.py`, `models.py` (`_pack_fireAt`, `modifyLoop`), `feedback.py` (`steerToPartition`).
4. Backend: `PhaseLocDataOpMsgs.py`, `InteractiveCmdMsgs.py`,
   `ArrayAndSocketDefsAndSetupFunctions.py` (`clearSteeringPartitionsOnConnect`).

**B. One-shot flag clear**
1. Client structs: `structure_defs.h` (`SYNCCommand_t.clear_user_flag_after`), `defined_vals_and_macros.h`.
2. Client behaviour: `control_struct_generators.h` (decode), `program_execution_handler.h`
   (`clearUserFlagAfterFire_f` and its call site), `enet_message_handler_funcs.h` (`already_counted`).
3. Host: `constants.py`, `commands.py`, `models.py` (encoding, range check).
4. Backend: passes it through.

**C. Result stamps**
1. Client structs: `structure_defs.h` (header union, `stamp_flags`, `SYNCCommand_t.stamp_loop*`,
   `dproc_stamp_count`), `defined_vals_and_macros.h`.
2. Client behaviour: `control_struct_generators.h` (resolve the loop), `program_execution_handler.h`
   (`stampDprocHeader_f`, capture at arm, reset in `executeSpecifiedCommand_f`), `rcv_funcs.h`.
3. Host: `constants.py`, `structures.py` (ctypes union), `wire_check.py`, `commands.py`, `models.py`
   (feature-bit and `clear_all` refusals).
4. Backend: `BufferCmdStructMsgs.py` (stamp vs ops 6/7).

Bench check (stays in sukesChip): `tools/diagnostics/steering_partition_check.py`, array only,
supply never connected.

## 7. Verified so far, and not

The new tests and the native harness are in `../sukeschip_checks/` (README there has the
commands); they are not in sukesChip and not in this repo's `pytest tests` run.

- `sukeschip_checks/partition_harness.c` passes against the worktree's client headers: partition
  reads with `mem_idx0` 0 and 5, a switch every frame, wrap, withheld iterations, the stamp index
  and counter reset, the one-shot clear, and the header offsets asserted in C.
- `sukeschip_checks/` host checks against the worktree: 70 passed. `test_dproc_stamp.py` covers the
  60-byte layout and offsets, the flag, encoding on/off, the ops 6/7 refusal (including after a
  pause or a finished modify) and the `clear_all` refusal.
- sukesChip host suite (worktree, fake-board and GUI tests excluded): 1007 passed, 4 failed, all 4
  pre-existing (LED-colour enum sync in `test_wire_format.py`, `test_pressure_plugin_deploy.py`).
  Fake-board tests, including `sukeschip_checks/hil_fakeboard_partition_resume.py`, need loopback
  aliases this Mac lacks.
- VPETS_motion_comp suite: passes.
- **Not tested**: the three client send sites themselves. The harness calls `stampDprocHeader_f`
  directly; the ordering (stamp after the arm-time copy and after ops 6/7, before every send) was
  checked by reading, twice, by two reviewers.
- Two review rounds: round 1 found the refusal bypass after a pause, the `clear_all` loss, and a
  false comment about `steering_loc`; all fixed and re-checked in round 2.
- **Nothing has run on boards.** The first hardware step is `steering_partition_check.py`
  (cold), then `VPETS_motion_comp/hw_oneshot.py` (cold), then `hw_loop.py`.
