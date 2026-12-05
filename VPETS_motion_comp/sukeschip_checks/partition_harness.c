/* Host-side harness for steering-location partitions (motion tracking).
 *
 * Compiles the whole client (HPSmain.c with main renamed) natively and drives, with no
 * FPGA and no host:
 *   - setSteeringLocPartitionSizes_f (tx_funcs.h): the partition table, mem_idx0 as the
 *     base row, clearing with count = size = 0, and its refusals
 *   - setActiveSteeringPartition_f and resumeMsgHandler_f (enet_message_handler_funcs.h):
 *     a switch carried on the realtime resume, an unflagged resume keeping the last one,
 *     and an out-of-range index refused with ERR_ILLEGAL_SET_FOCAL_LOCATION_PARTITION_VALUES
 *   - cmdNucleationTime_f (program_execution_handler.h): the row a loop-steered fire
 *     reads is loop.current_idx + base + partition*size, so a switch changes WHICH block
 *     and never the location within it
 *   - bufferTransducerCommandExecutionSettings_f: the per-element phase delay, t_nuc and
 *     charge time, and the header's steering_loc / cur_steering_idx, from that row
 *   - bufferReceiveCommandExecutionSettings_f: the receive side's own read of the offset
 *     (phase delay, t_nuc, pd_loop_val) agrees with the transmit side's
 *   - the build-time bounds, taken over EVERY partition (base + k*size + loc) and over no
 *     row outside them: max_t_nuc in bufferTransducerFireCmd_f, txPdRangeOverLoop_f and
 *     txSlotsGapCheck_f (control_struct_generators.h); and the build refusing a steering
 *     or ctfromidx loop longer than a partition
 *   - beginSyncCmd(clear_user_flag_after=): the flag is zeroed by syncCommandInterruptHandler_f
 *     on the pass that leaves the fired command, before the walk reads it (a real beginIf
 *     tree), and resumeMsgHandler_f does not re-apply a counted resume's user flag
 *   - beginSyncCmd(stamp_loop=): makeSynchronousCmdBlock_f resolving the loop, the index
 *     captured at arm (executeSyncCommand_f) and written by stampDprocHeader_f (flagged,
 *     over steering_loc) equal to the loop counter the next loc='<loop>' fire reads,
 *     stamp_count reset by executeSpecifiedCommand_f, through the real walk; no stamp
 *     over board data ops 6/7
 * The hardware registers these write are pointed at host memory (regs[] below).
 *
 * build + run, from this directory, against the client headers of the sukesChip checkout
 * at $SUKESCHIP (the binary goes wherever you point -o):
 *   Linux:  gcc -O1 -Dtest_compile -I"$SUKESCHIP/histotripsy/client" partition_harness.c \
 *               -o /tmp/partition_harness -lm -pthread && /tmp/partition_harness
 *   macOS:  clang -O1 -w -Dtest_compile -include macos_shim/linuxshim.h \
 *               -Imacos_shim -I"$SUKESCHIP/histotripsy/client" partition_harness.c \
 *               -o /tmp/partition_harness -lm -pthread -Wl,-undefined,dynamic_lookup && /tmp/partition_harness
 *           (macos_shim/: Linux-only headers stubbed so the client compiles; nothing in them is called)
 */
#define main hps_client_main
#include "HPSmain.c"
#undef main

#define FAIL(...) do{ fprintf(stderr,"FAIL: " __VA_ARGS__); fprintf(stderr,"\n"); exit(1); }while(0)
#define CHECK(c, ...) do{ if ( !(c) ) FAIL(__VA_ARGS__); }while(0)

enum { K = 3, N = 4 };              /* partitions x locations per partition */

static SUBSYSContainer_t *S;
static uint32_t resume_counter;

static int setPartitions(uint8_t count, uint32_t size, uint32_t base, uint8_t active){
    FMSG_t m; memset(&m,0,sizeof m);
    m.u8[2] = count; m.u8[3] = active; m.u32[1] = size; m.u32[2] = base;
    return setSteeringLocPartitionSizes_f(S,&m);
}

/* A realtime-style resume carrying only the partition (or nothing, flagged = 0). */
static int resume(int flagged, uint8_t idx){
    FMSG_t m; RESUMEMessage_t *r = (RESUMEMessage_t *)&m;
    memset(&m,0,sizeof m);
    r->resume_msg_counter = ++resume_counter;
    if ( flagged ){
        r->resume_flags = RESUME_FLAGS_SET_ACTIVE_STEERING_PARTITION;
        r->set_active_steering_partition = idx;
    }
    return resumeMsgHandler_f(S,&m);
}

static void clearErr(void){ memset(&S->err_msg,0,sizeof S->err_msg); S->err_count = 0; }

static void expectErr(const char *what){
    CHECK(S->err_count == 1 && S->err_msg.u8[2] == ERR_ILLEGAL_SET_FOCAL_LOCATION_PARTITION_VALUES,
          "%s: want one ERR_ILLEGAL_SET_FOCAL_LOCATION_PARTITION_VALUES, got count %u code %u",
          what, S->err_count, S->err_msg.u8[2]);
    clearErr();
}

/* The row a fire with loc='<loop>' reads this pulse, as the client resolves it. */
static int64_t firedRow(SYNCCommand_t *scmd){
    XYZCoord_t off = S->pld.live_steering_offset;
    uint32_t cidx = 0xFFFFFFFF; uint16_t ct = 0;
    int64_t row = cmdNucleationTime_f(S, scmd, S->pld.current_focal_location_memidx_offset, &off, &cidx, &ct);
    CHECK(scmd->pulse_nuc.t_nuc == S->amr->t_nuc[row], "t_nuc not read from row %lld", (long long)row);
    return row;
}


/* ---- per-element reads and build-time bounds: a two-element board ---- */
enum { NDEV = 2, NROWS = 64 };
static uint32_t regs[64];               /* stands in for the tx / rx register file */

static uint16_t pdOf(uint32_t row, uint32_t dev){ return (uint16_t)( 10*row + dev + 1 ); }
static uint16_t ctOf(uint32_t row, uint32_t dev){ return (uint16_t)( 200 + 2*row + dev ); }

static void setupBoard(void){
    static DEVICEMapping_t dm;
    static DEVICEConfiguration_t dc[NDEV], *dcp[NDEV];
    static uint16_t idx[NDEV];
    static uint8_t good[NDEV];
    uint32_t i, r, d;
    for( i = 0 ; i < NDEV ; i++ ){
        idx[i] = (uint16_t)i; good[i] = 1; dcp[i] = &dc[i];
        dc[i].device_type = TX_DEVICE | RX_DEVICE | FIXED_POSITION_DEVICES;
    }
    dm.local.member_count = dm.global.member_count = dm.global.good_member_count = NDEV;
    dm.local.dev_type_inclusive_global_idxs = dm.local.delay_table_idxs = dm.global.dev_type_inclusive_idxs = idx;
    dm.local.device_configuration = dcp;
    S->hc = calloc(1,sizeof *S->hc);
    S->hc->good_transmit_element_mask = good;
    S->hc->transmit_devices.inclusive.position_agnostic = S->hc->transmit_devices.inclusive.defined_position = &dm;
    S->hc->receive_devices.inclusive.position_agnostic = S->hc->receive_devices.inclusive.defined_position = &dm;
    S->hc->transmit_receive_devices.inclusive.position_agnostic = &dm;
    S->hc->transmit_receive_devices.inclusive.defined_position = &dm;

    S->amr->phase_delays = calloc(NROWS*MAX_DEVICES_PER_BOARD,sizeof(uint16_t));
    S->amr->charge_times = calloc(NROWS*MAX_TX_DEVICES_PER_BOARD,sizeof(uint16_t));
    S->amr->steering_coordinates = calloc(NROWS,sizeof(XYZCoord_t));
    S->amr->tmp_active_transmit_element_list = calloc(MAX_TX_DEVICES_PER_BOARD,sizeof(uint8_t));
    for( r = 0 ; r < NROWS ; r++ ){
        S->amr->steering_coordinates[r].x = (float)r;
        for( d = 0 ; d < NDEV ; d++ ){
            S->amr->phase_delays[r*MAX_DEVICES_PER_BOARD + d] = pdOf(r,d);
            S->amr->charge_times[r*MAX_TX_DEVICES_PER_BOARD + d] = ctOf(r,d);
        }
    }
    S->tx->hardware_ac_delays = calloc(MAX_TX_DEVICES_PER_BOARD,sizeof(uint32_t));
    S->rcv->hardware_ac_delays = calloc(MAX_RX_DEVICES_PER_BOARD,sizeof(uint32_t));
    for( i = 0 ; i < NDEV ; i++ ){
        S->tx->hw_reg[i].phase_charge = S->tx->hw_reg[i].fire_delay = S->tx->hw_reg[i].burst_count
            = S->tx->hw_reg[i].burst_period = S->tx->hw_reg[i].damp = S->tx->hw_reg[i].class_d = regs;
        S->rcv->hw_reg[i].hw_settings = S->rcv->hw_reg[i].tAcq0 = S->rcv->hw_reg[i].burst_period = regs;
    }
    S->tx->charge_limit = S->tx->charge_limit_ref = 1000;
    S->transducer_header = calloc(MAX_TX_DEVICES_PER_BOARD,sizeof(TRANSDUCERHeader_t));
    S->receiver_header = calloc(MAX_RX_DEVICES_PER_BOARD,sizeof(RECEIVERHeader_t));
    S->sync_cmd_header = calloc(1,sizeof(SYNCCommandHeaderMsg_t));
}

/* A fresh sync command made current, as a block under construction or being executed. */
static SYNCCommand_t *freshSync(void){
    COMMANDContainer_t *c = calloc(1,sizeof(COMMANDContainer_t));
    SYNCCommand_t *sc = calloc(1,sizeof(SYNCCommand_t));
    c->cmd_type = SYNC_CMD; c->cmd = sc;
    *(S->cur_cmd) = c;
    return sc;
}

/* fireAt(loc='<loop>', ct=100) on both elements, through the real build. */
static int buildLoopFire(SYNCCommand_t **out, uint16_t loop_id){
    FMSG_t m; transducerFireCmdSettingsUpdateMsg_t *f = (transducerFireCmdSettingsUpdateMsg_t *)&m;
    memset(&m,0,sizeof m);
    f->flags = FIRE_AT_MSG_SET_PHASE_DELAYS_FROM_LOOP_IDX | FIRE_AT_MSG_SET_FIXED_CHARGE_TIME;
    f->ct_val = 100; f->pd_loop_id = loop_id;
    *out = freshSync();
    return bufferTransducerFireCmd_f(S,&m);
}

/* A sync command that arms with no fire of its own (as the harness's board needs). */
static COMMANDContainer_t *plainSync(uint16_t clear_after){
    COMMANDContainer_t *c = calloc(1,sizeof(COMMANDContainer_t));
    SYNCCommand_t *sc = calloc(1,sizeof(SYNCCommand_t));
    int d;
    c->cmd_type = SYNC_CMD; c->cmd = sc;
    for( d = 0 ; d < NDEV ; d++ ) sc->transducer[d].delay_vals = &sc->device_delays[d];
    sc->clear_user_flag_after = clear_after;
    return c;
}

/* The sync command at a boundary, as the board handles it: syncCommandInterruptHandler_f. */
static int boundary(COMMANDContainer_t *fired){
    *(S->cur_cmd) = fired;
    S->ctrl.upcoming_events |= EXECUTION_EVENT_SYNC_COMMAND_INTERRUPT;
    return syncCommandInterruptHandler_f(S);
}

/* fireAt(loc='<pd loop>', ctfromidx='<ct loop>'): the charge-time table is offset by
 * partition like the steering table, so its loop must fit a partition too. */
static int buildCtLoopFire(SYNCCommand_t **out, uint16_t pd_id, uint16_t ct_id){
    FMSG_t m; transducerFireCmdSettingsUpdateMsg_t *f = (transducerFireCmdSettingsUpdateMsg_t *)&m;
    memset(&m,0,sizeof m);
    f->flags = FIRE_AT_MSG_SET_PHASE_DELAYS_FROM_LOOP_IDX | FIRE_AT_MSG_SET_CHARGE_TIME_FROM_LOOP_IDX;
    f->ct_loop_id = ct_id; f->pd_loop_id = pd_id;
    *out = freshSync();
    return bufferTransducerFireCmd_f(S,&m);
}

/* Main slot loop-steered (pd from the table, ct 100 at fire delay 0) and one sub slot at
 * a fixed pd of 0, ct 100, fire delay 2000: charges [900 + pd, 1000 + pd] and [2900, 3000]
 * clear TX_SLOT_MIN_GAP_CYCLES (500) unless a row's phase delay lies in (1400, 2600). */
static int gapCheck(COMMANDContainer_t *loop){
    SYNCCommand_t *sc = freshSync();
    int d;
    sc->tx_sub.defined = 0x3;
    sc->nuc_ref.pd_loop = loop;
    sc->tx_sub.sub[0].own_elements = 1;
    for( d = 0 ; d < NDEV ; d++ ){
        TRANSDUCERCmd_t *mt = &sc->transducer[d], *st = &sc->tx_sub.sub[0].transducer[d];
        mt->delay_vals = &sc->device_delays[d];
        mt->set_ct_fixed_val = 1; mt->set_pd_from_memidx = 1;
        sc->device_delays[d].charge_time = 100; sc->device_delays[d].pd_loop = loop;
        st->delay_vals = &sc->tx_sub.sub[0].device_delays[d];
        st->set_ct_fixed_val = 1; st->set_pd_fixed_val = 1;
        st->delay_vals->charge_time = 100; st->delay_vals->fire_delay = 2000;
    }
    clearErr();
    return txSlotsGapCheck_f(S,sc);
}

int main(void){
    int i, k;
    COMMANDContainer_t *loc_loop = calloc(1,sizeof(COMMANDContainer_t));
    SYNCCommand_t *scmd = calloc(1,sizeof(SYNCCommand_t));

    S = calloc(1,sizeof *S);
    S->rcv = calloc(1,sizeof *S->rcv); S->rcv->ssc = S;
    S->tx = calloc(1,sizeof *S->tx);
    S->amr = calloc(1,sizeof *S->amr);
    S->amr->t_nuc = calloc(MAX_STEERING_LOCS,sizeof(uint16_t));
    S->cmd0 = calloc(1,sizeof(COMMANDContainer_t));
    S->cur_cmd = calloc(1,sizeof(COMMANDContainer_t *)); *(S->cur_cmd) = S->cmd0;
    S->cond_vals = calloc(MAX_CONDITIONAL_U32VAL_FLAG_COUNT,sizeof(CONDITIONALValue_t));
    for( i = 0 ; i < MAX_STEERING_LOCS ; i++ ) S->amr->t_nuc[i] = (uint16_t)( 1000 + i );
    scmd->nuc_ref.pd_loop = loc_loop;                       /* fireAt(loc='<loop>') */

    /* 1. K partitions of N after a K*N upload, starting at partition 1 */
    S->pld.is_set.steering_locations = 1; S->pld.focal_location_count = K*N;
    CHECK(setPartitions(K,N,0,1) && !S->err_count, "valid setup refused");
    CHECK(S->pld.current_focal_location_memidx_offset == N, "active_part=1: offset %u", S->pld.current_focal_location_memidx_offset);

    /* 2. switch on the resume; location index i is untouched and composes with the block */
    for( k = 0 ; k < K ; k++ ){
        CHECK(resume(1,(uint8_t)k) && !S->err_count, "resume to partition %d refused", k);
        CHECK(S->pld.current_steering_loc_partition == k, "partition %u after resume %d", S->pld.current_steering_loc_partition, k);
        for( i = 0 ; i < N ; i++ ){
            loc_loop->loop.current_idx = i;
            CHECK(firedRow(scmd) == k*N + i, "partition %d loc %d read row %lld", k, i, (long long)firedRow(scmd));
        }
    }
    loc_loop->loop.current_idx = 2;
    CHECK(resume(1,0) && firedRow(scmd) == 2, "switch to 0 at loc 2");
    CHECK(resume(1,2) && firedRow(scmd) == 2*N + 2 && loc_loop->loop.current_idx == 2,
          "switch to 2 at loc 2 moved the location: row %lld", (long long)firedRow(scmd));

    /* 3. an unflagged resume (or a flagged one naming the active partition) keeps it */
    CHECK(resume(0,0) && S->pld.current_steering_loc_partition == 2, "unflagged resume reset the partition");
    CHECK(resume(1,2) && S->pld.current_steering_loc_partition == 2 && !S->err_count, "same-partition resume");

    /* 4. out of range: refused with an error, the active partition kept, handler returns 0 */
    CHECK(!resume(1,K), "out-of-range resume returned non-zero");
    expectErr("resume to partition K");
    CHECK(S->pld.current_steering_loc_partition == 2 && S->pld.current_focal_location_memidx_offset == 2*N,
          "out-of-range resume moved the partition to %u", S->pld.current_steering_loc_partition);
    CHECK(!setActiveSteeringPartition_f(S,255), "partition 255 accepted");
    expectErr("interactive partition 255");

    /* 5. mem_idx0: partitions start at row 5; rows 0..4 belong to no partition */
    S->pld.focal_location_count = 5 + K*N;
    CHECK(setPartitions(K,N,5,0) && !S->err_count, "mem_idx0=5 refused");
    CHECK(S->pld.current_focal_location_memidx_offset == 5, "mem_idx0=5 offset %u", S->pld.current_focal_location_memidx_offset);
    loc_loop->loop.current_idx = 3;
    CHECK(resume(1,2) && firedRow(scmd) == 5 + 2*N + 3, "mem_idx0=5 partition 2 loc 3 read row %lld", (long long)firedRow(scmd));
    CHECK(!setPartitions(K,N,6,0), "partition table past the upload accepted");
    expectErr("mem_idx0 + K*N > uploaded");

    /* 6. clearing returns to the identity, from any partition */
    CHECK(setPartitions(K,N,5,2) && S->pld.current_focal_location_memidx_offset == 5 + 2*N, "re-setup");
    CHECK(setPartitions(0,0,0,0) && !S->err_count, "clear refused");
    CHECK(!S->pld.is_set.focal_location_partitions && S->pld.current_steering_loc_partition == 0
          && S->pld.current_focal_location_memidx_offset == 0, "clear left offset %u", S->pld.current_focal_location_memidx_offset);
    CHECK(resume(1,0) && firedRow(scmd) == 3, "partition 0 with none set");
    CHECK(!resume(1,1), "partition 1 with none set accepted");
    expectErr("resume to partition 1 with none set");

    /* 7. refusals, each of which also leaves the identity behind */
    S->pld.focal_location_count = K*N;
    CHECK(setPartitions(K,N,0,1), "setup before refusals");
    CHECK(!setPartitions(K,N,0,K), "active_part == count accepted");
    expectErr("active_part == count");
    CHECK(S->pld.current_focal_location_memidx_offset == 0 && !S->pld.is_set.focal_location_partitions,
          "refused setup kept a stale offset %u", S->pld.current_focal_location_memidx_offset);
    CHECK(!setPartitions(1,0,0,0), "count=1 size=0 accepted by the client");   /* the backend sends 0,0 */
    expectErr("count=1 size=0");
    CHECK(!setPartitions(K,N+1,0,0), "K*(N+1) > uploaded accepted");
    expectErr("K*(N+1) > uploaded");
    S->pld.is_set.steering_locations = 0;                    /* partitions first, upload second */
    CHECK(setPartitions(K,N,0,0) && !S->err_count, "partitions before the upload refused");
    CHECK(!setPartitions(255,MAX_STEERING_LOCS,0xFFFFFFFFu,0), "wrapping base + count*size accepted");
    expectErr("base + count*size wraps");

    /* 8. per element, transmit: phase delay, t_nuc and charge time come from row
     *    base + k*N + loc, and the header reports that row's location */
    setupBoard();
    S->pld.is_set.steering_locations = 1; S->pld.focal_location_count = 5 + K*N;
    {
        SYNCCommand_t *ex = freshSync();
        TXRXDeviceDelays_t rx_dd[NDEV];
        uint32_t base, row, d;
        memset(rx_dd,0,sizeof rx_dd);
        ex->nuc_ref.pd_loop = loc_loop;
        for( d = 0 ; d < NDEV ; d++ ){
            ex->transducer[d].delay_vals = &ex->device_delays[d];
            ex->transducer[d].set_ct_from_memidx = 1; ex->transducer[d].set_pd_from_memidx = 1;
            ex->device_delays[d].pd_loop = ex->device_delays[d].ct_loop = loc_loop;
            ex->receiver[d].delay_vals = &rx_dd[d];
            ex->receiver[d].reclen = 1;
            rx_dd[d].pd_loop = loc_loop;
        }
        for( base = 0 ; base <= 5 ; base += 5 ){
            CHECK(setPartitions(K,N,base,0) && !S->err_count, "setup base %u", base);
            for( k = 0 ; k < K ; k++ ){
                CHECK(resume(1,(uint8_t)k), "resume %d", k);
                for( i = 0 ; i < N ; i++ ){
                    loc_loop->loop.current_idx = i;
                    row = base + k*N + i;
                    bufferTransducerCommandExecutionSettings_f(S);
                    for( d = 0 ; d < NDEV ; d++ ){
                        CHECK(ex->device_delays[d].phase_delay == pdOf(row,d), "tx pd base %u k %d loc %d el %u: %u",
                              base, k, i, d, ex->device_delays[d].phase_delay);
                        CHECK(ex->device_delays[d].t_nuc == S->amr->t_nuc[row], "tx t_nuc base %u k %d loc %d", base, k, i);
                        CHECK(ex->device_delays[d].charge_time == ctOf(row,d), "tx ct base %u k %d loc %d el %u: %u",
                              base, k, i, d, ex->device_delays[d].charge_time);
                    }
                    CHECK(S->sync_cmd_header->steering_loc.x == (float)row && S->ctrl.cur_steering_idx == row,
                          "header row %g idx %u, want %u", S->sync_cmd_header->steering_loc.x, S->ctrl.cur_steering_idx, row);

    /* 9. ... and receive: its own snapshot of the offset reads the same row */
                    bufferReceiveCommandExecutionSettings_f(S);
                    for( d = 0 ; d < NDEV ; d++ ){
                        CHECK(S->receiver_header[d].pd_loop_val == row && rx_dd[d].phase_delay == pdOf(row,d)
                              && rx_dd[d].t_nuc == S->amr->t_nuc[row],
                              "rx base %u k %d loc %d el %u: row %u pd %u", base, k, i, d,
                              S->receiver_header[d].pd_loop_val, rx_dd[d].phase_delay);
                    }
                }
            }
        }
    }

    /* 10. build-time max_t_nuc covers every partition and no row outside them */
    {
        SYNCCommand_t *b;
        uint16_t big = 60000, other = 59000;
        loc_loop->user_supplied_cmd_id = 7;
        loc_loop->loop.start_idx = 0; loc_loop->loop.end_idx = N; loc_loop->loop.step_size = 1;
        S->cmd0->next = loc_loop;
        for( i = 0 ; i < NROWS ; i++ ) S->amr->t_nuc[i] = 100;
        S->amr->t_nuc[2*N + 1] = big;                       /* partition 2 (base 0) */
        S->amr->t_nuc[N + 2] = other;                       /* partition 1 (base 0) */

        CHECK(setPartitions(K,N,0,0) && !S->err_count, "bounds setup");
        clearErr();
        CHECK(buildLoopFire(&b,7), "partitioned build refused (err %u)", S->err_msg.u8[2]);
        CHECK(b->max_t_nuc == big, "max_t_nuc %u misses partition 2 (%u)", b->max_t_nuc, big);

        CHECK(setPartitions(0,0,0,0), "clear");
        CHECK(buildLoopFire(&b,7) && b->max_t_nuc == 100, "unpartitioned max_t_nuc %u, want rows 0..N-1 only", b->max_t_nuc);

        S->amr->t_nuc[2*N + 1] = 100;
        S->amr->t_nuc[2] = big;                             /* below mem_idx0: no partition's */
        CHECK(setPartitions(K,N,5,0), "base 5");
        CHECK(buildLoopFire(&b,7) && b->max_t_nuc == other,
              "mem_idx0=5 max_t_nuc %u, want %u (row N+2 is partition 0 loc %d)", b->max_t_nuc, other, N + 2 - 5);
        S->amr->t_nuc[2] = 100; S->amr->t_nuc[N + 2] = 100;

        /* the build refuses a loop longer than a partition */
        loc_loop->loop.end_idx = N + 1;
        clearErr();
        CHECK(!buildLoopFire(&b,7), "loop end N+1 built against partitions of N");
        expectErr("loop longer than a partition");
        loc_loop->loop.end_idx = N;

        /* ... and a ctfromidx loop longer than a partition, with the steering loop fitting */
        {
            COMMANDContainer_t *ct_loop = calloc(1,sizeof(COMMANDContainer_t));
            ct_loop->user_supplied_cmd_id = 8;
            ct_loop->loop.start_idx = 0; ct_loop->loop.end_idx = N; ct_loop->loop.step_size = 1;
            loc_loop->next = ct_loop;
            clearErr();
            CHECK(buildCtLoopFire(&b,7,8) && !S->err_count, "ctfromidx loop of N refused (err %u)", S->err_msg.u8[2]);
            ct_loop->loop.end_idx = N + 1;
            CHECK(!buildCtLoopFire(&b,7,8), "ctfromidx loop end N+1 built against partitions of N");
            expectErr("ct loop longer than a partition");
            CHECK(setPartitions(0,0,0,0), "clear");
            CHECK(buildCtLoopFire(&b,7,8) && !S->err_count, "unpartitioned ctfromidx loop of N+1 refused");
            loc_loop->next = NULL;
        }
    }

    /* 11. txPdRangeOverLoop_f and txSlotsGapCheck_f take every partition's rows */
    {
        uint32_t lo, hi, save_a, save_b;
        CHECK(setPartitions(K,N,0,0), "range setup");
        save_a = S->amr->phase_delays[(2*N + 3)*MAX_DEVICES_PER_BOARD];
        save_b = S->amr->phase_delays[(N + 1)*MAX_DEVICES_PER_BOARD];
        S->amr->phase_delays[(2*N + 3)*MAX_DEVICES_PER_BOARD] = 2000;
        S->amr->phase_delays[(N + 1)*MAX_DEVICES_PER_BOARD] = 0;
        txPdRangeOverLoop_f(S, loc_loop, 0, &lo, &hi);
        CHECK(lo == 0 && hi == 2000, "partitioned pd range [%u, %u], want [0, 2000]", lo, hi);
        CHECK(setPartitions(0,0,0,0), "clear");
        txPdRangeOverLoop_f(S, loc_loop, 0, &lo, &hi);
        CHECK(lo == pdOf(0,0) && hi == pdOf(N-1,0), "unpartitioned pd range [%u, %u]", lo, hi);

        /* the 2000 row (partition 2, loc 3) crowds the sub slot only when partition 2 exists */
        CHECK(gapCheck(loc_loop), "gap check unpartitioned failed");
        CHECK(setPartitions(K,N,0,0), "gap setup");
        CHECK(!gapCheck(loc_loop) && S->err_msg.u8[2] == ERR_FIRE_AT_SLOTS_TOO_CLOSE,
              "slot gap missed partition 2's row");
        S->amr->phase_delays[(2*N + 3)*MAX_DEVICES_PER_BOARD] = save_a;
        S->amr->phase_delays[(N + 1)*MAX_DEVICES_PER_BOARD] = save_b;
        CHECK(gapCheck(loc_loop), "gap check with partition 2 restored failed");
        /* mem_idx0=5: rows 0..4 belong to no partition, so a crowding row there is ignored */
        S->amr->phase_delays[2*MAX_DEVICES_PER_BOARD] = 2000;
        CHECK(setPartitions(K,N,5,0), "gap base 5");
        CHECK(gapCheck(loc_loop), "gap check counted row 2 (below mem_idx0)");
        S->amr->phase_delays[(5 + 2*N)*MAX_DEVICES_PER_BOARD] = 2000;
        CHECK(!gapCheck(loc_loop), "gap check missed mem_idx0=5 partition 2 loc 0");
        clearErr();
    }

    /* 12. beginSyncCmd(clear_user_flag_after=n): user flag n is zeroed on the boundary pass
     *     that leaves the fired command, before the walk evaluates the next beginIf on it;
     *     not when the command is built or armed, not on a held pass; no other flag, and not
     *     the partition state, changes. The tree is the treatment script's frame:
     *         treat (clears FLAG) -> if FLAG: again -> else idle */
    {
        enum { FLAG = USER_FLAG_DEMO_BASE + 1 };
        static uint32_t ctl_regs[8];
        COMMANDContainer_t *treat = plainSync(CLEAR_USER_FLAG_AFTER_FIRE_SET | FLAG);
        COMMANDContainer_t *again = plainSync(0), *idle = plainSync(0);
        COMMANDContainer_t *gate = calloc(1,sizeof(COMMANDContainer_t));
        FMSG_t bm; BEGINSyncCmdMsg_t *b = (BEGINSyncCmdMsg_t *)&bm;

        S->sync_cmd_execution_reg = &ctl_regs[0]; S->sync_cmd_duration_reg = &ctl_regs[1];
        S->var_atten_delay_reg = &ctl_regs[2]; S->var_atten_duration_reg = &ctl_regs[3];
        S->trig_mem_instr_len_reg = &ctl_regs[4]; S->rcv->state_reset_reg = &ctl_regs[5];
        S->cmd_container_header = calloc(1,sizeof(COMMANDContainerHeaderMsg_t));
        gate->cmd_type = CONDITIONAL_CMD; gate->num_conds = 1;
        gate->cond[0].cond_type = RELATIONAL_COND; gate->cond[0].cond_operator = NOT_EQUALS;
        gate->cond[0].lval_dtype = COND_VAL_PTR; gate->cond[0].lval.val_ptr = &S->cond_vals[FLAG];
        gate->cond[0].rval_dtype = COND_VAL; gate->cond[0].rval.u32 = 0;
        gate->child = again; gate->exec_next = idle;
        treat->exec_next = gate;
        CHECK(setPartitions(K,N,0,2) && !S->err_count, "partitions for the flag clear");

        /* the build: u32[0] = SET | n, and nothing else of the message moves */
        memset(&bm,0,sizeof bm);
        b->msg_case = CASE_MAKE_CMD_STRUCT; b->msg_subcase = SUBCASE_BEGIN_SYNCHRONOUS_CMD_BLOCK;
        b->u32[0] = CLEAR_USER_FLAG_AFTER_FIRE_SET | FLAG;
        S->cond_vals[FLAG].u32 = 1;
        CHECK(makeSynchronousCmdBlock_f(S,&bm) && !S->err_count, "begin sync with a flag clear refused");
        CHECK(((SYNCCommand_t *)(*(S->cur_cmd))->cmd)->clear_user_flag_after == ( CLEAR_USER_FLAG_AFTER_FIRE_SET | FLAG ),
              "built clear_user_flag_after %#x", ((SYNCCommand_t *)(*(S->cur_cmd))->cmd)->clear_user_flag_after);
        (*(S->cur_cmd))->build_flags.build_complete = 1;           /* as endSyncCmd leaves it */
        b->u32[0] = 0;
        CHECK(makeSynchronousCmdBlock_f(S,&bm) && ((SYNCCommand_t *)(*(S->cur_cmd))->cmd)->clear_user_flag_after == 0,
              "begin sync without the option armed a clear");
        CHECK(S->cond_vals[FLAG].u32 == 1, "the build touched the flag");

        /* armed (the per-pulse buffering): not yet */
        *(S->cur_cmd) = treat;
        bufferTransducerCommandExecutionSettings_f(S);
        CHECK(S->cond_vals[FLAG].u32 == 1, "flag cleared when the command was armed, before it fired");

        /* a held pass does not leave the command: not yet */
        S->ctrl.waiting_for_rcv_post_thread = 1;
        boundary(treat);
        CHECK(S->cond_vals[FLAG].u32 == 1, "flag cleared on a held pass");
        S->ctrl.waiting_for_rcv_post_thread = 0;

        /* the pass that goes on: cleared, so the beginIf takes the idle branch */
        S->cond_vals[7].u32 = 5; S->cond_vals[FLAG + 1].u32 = 3; S->cond_vals[FLAG - 1].u32 = 0;
        S->ctrl.cmds_are_active = 1;
        CHECK(boundary(treat) == 1 && !S->err_count, "boundary pass failed (err %u)", S->err_msg.u8[2]);
        CHECK(S->cond_vals[FLAG].u32 == 0, "flag %u after the command fired", S->cond_vals[FLAG].u32);
        CHECK(*(S->cur_cmd) == idle && idle->this_command_execution_count == 1 && again->this_command_execution_count == 0,
              "the walk read the flag before the clear: armed %s",
              ( *(S->cur_cmd) == again ) ? "the gated command" : "something else");
        CHECK(S->cond_vals[7].u32 == 5 && S->cond_vals[FLAG + 1].u32 == 3 && S->cond_vals[FLAG - 1].u32 == 0,
              "another flag changed");
        CHECK(S->pld.is_set.focal_location_partitions && S->pld.current_steering_loc_partition == 2
              && S->pld.current_focal_location_memidx_offset == 2*N, "the clear moved the partition state");

        /* a command without the option clears nothing */
        S->cond_vals[FLAG].u32 = 1;
        idle->exec_next = gate;
        CHECK(boundary(idle) == 1 && S->cond_vals[FLAG].u32 == 1 && *(S->cur_cmd) == again,
              "a command without clear_user_flag_after cleared the flag");

        /* 13. a resume the board has already counted (the backend's timeout replay) does not
         *     re-apply its user flag; a new one, or a board that missed it, does */
        S->cond_vals[FLAG].u32 = 0;
        {
            FMSG_t m; RESUMEMessage_t *r = (RESUMEMessage_t *)&m;
            uint32_t counted = resume_counter;
            memset(&m,0,sizeof m);
            r->resume_msg_counter = ++resume_counter;
            r->resume_flags = RESUME_FLAGS_SET_USER_FLAG; r->user_flag_num = FLAG; r->user_flag_val = 1;
            CHECK(resumeMsgHandler_f(S,&m) && S->cond_vals[FLAG].u32 == 1, "new resume did not set the flag");
            S->cond_vals[FLAG].u32 = 0;                             /* the treatment fired and cleared it */
            m.u32[1] = EXECUTION_EVENT_REALTIME_DATA_TRANSFER;      /* waiting on that event: let through */
            S->ctrl.active_events |= EXECUTION_EVENT_REALTIME_DATA_TRANSFER;
            CHECK(resumeMsgHandler_f(S,&m) && !( S->ctrl.active_events & EXECUTION_EVENT_REALTIME_DATA_TRANSFER ),
                  "the replay did not release the wait");
            CHECK(S->cond_vals[FLAG].u32 == 0, "the replay re-armed the cleared flag");
            S->resume_msg_counter = counted;                        /* a board that missed it */
            CHECK(resumeMsgHandler_f(S,&m) && S->cond_vals[FLAG].u32 == 1, "a missed resume's flag was dropped");
        }
        CHECK(setPartitions(0,0,0,0), "clear");
        S->ctrl.cmds_are_active = 0;
    }

    /* 14. beginSyncCmd(stamp_loop=): the result header of a fixed-location interrogation
     *     carries the location loop's counter, and the loc='<loop>' fire that follows in the
     *     same iteration reads row mem_idx0 + p*N + that counter, p being the partition the
     *     resume switched to. Across the loop's wrap, across withheld iterations (the else
     *     branch: no fire, the counter still advances), with mem_idx0 0 and 5; stamp_count
     *     +1 per stamped result and back to 1 at the next program start. The real walk,
     *     from executeSpecifiedCommand_f, over the treatment script's tree:
     *         passes (for) > locs (for, N) > [ interrog (stamp locs),
     *                                          if FIRE: treat (loc=locs) else idle ] */
    {
        enum { FIRE = USER_FLAG_DEMO_BASE + 1, PASSES_ID = 20, LOCS_ID = 21, FRAMES = 3*N + 2 };
        static uint32_t ctl_regs[8];
        COMMANDContainer_t *passes = calloc(1,sizeof(COMMANDContainer_t)), *locs = calloc(1,sizeof(COMMANDContainer_t));
        COMMANDContainer_t *gate = calloc(1,sizeof(COMMANDContainer_t));
        COMMANDContainer_t *treat = plainSync(0), *idle = plainSync(0), *interrog;
        SYNCCommand_t *iscmd, *tscmd = (SYNCCommand_t *)treat->cmd;
        DATAProcResultHeaderMsg_t h;
        FMSG_t bm, em; BEGINSyncCmdMsg_t *b = (BEGINSyncCmdMsg_t *)&bm;
        uint32_t base, f, k, d, run;

        /* the stamp sits inside the 60-byte header: flags at 7, over steering_loc at 8..19 */
        CHECK(sizeof(DATAProcResultHeaderMsg_t) == 60 && offsetof(DATAProcResultHeaderMsg_t, stamp_flags) == 7
              && offsetof(DATAProcResultHeaderMsg_t, steering_loc) == 8 && offsetof(DATAProcResultHeaderMsg_t, stamp_loop_idx) == 8
              && offsetof(DATAProcResultHeaderMsg_t, stamp_count) == 12 && offsetof(DATAProcResultHeaderMsg_t, stamp_reserved) == 16
              && offsetof(DATAProcResultHeaderMsg_t, f) == 20, "result header layout");
        S->control_state_reg = &ctl_regs[6];
        passes->cmd_type = FOR_LOOP_CMD; passes->user_supplied_cmd_id = PASSES_ID;
        passes->loop.end_idx = 1000; passes->loop.step_size = 1;
        locs->cmd_type = FOR_LOOP_CMD; locs->user_supplied_cmd_id = LOCS_ID;
        locs->loop.end_idx = N; locs->loop.step_size = 1;
        S->cmd0->next = passes; passes->prev = S->cmd0; passes->next = locs; locs->prev = passes;
        locs->parent = passes; S->cur_parent_cmd = locs;

        /* the build: an unknown loop id is refused and nothing is appended; 0 = no stamp */
        memset(&bm,0,sizeof bm);
        b->msg_case = CASE_MAKE_CMD_STRUCT; b->msg_subcase = SUBCASE_BEGIN_SYNCHRONOUS_CMD_BLOCK;
        b->u32[1] = STAMP_DPROC_LOOP_SET | 99;
        clearErr();
        CHECK(!makeSynchronousCmdBlock_f(S,&bm) && S->err_msg.u8[2] == ERR_FIRE_AT_PD_LOOP_POINTER_NOT_FOUND
              && !locs->next, "stamp_loop naming no loop was built");
        clearErr();
        b->u32[1] = STAMP_DPROC_LOOP_SET | PASSES_ID;
        CHECK(makeSynchronousCmdBlock_f(S,&bm) && ((SYNCCommand_t *)locs->next->cmd)->stamp_loop == passes,
              "stamp_loop=passes resolved to %p", (void *)((SYNCCommand_t *)locs->next->cmd)->stamp_loop);
        locs->next->build_flags.build_complete = 1;
        b->u32[1] = 0;
        CHECK(makeSynchronousCmdBlock_f(S,&bm) && !((SYNCCommand_t *)(*(S->cur_cmd))->cmd)->stamp_loop, "no stamp_loop, stamped");
        locs->next = NULL;
        b->u32[1] = STAMP_DPROC_LOOP_SET | LOCS_ID;
        CHECK(makeSynchronousCmdBlock_f(S,&bm) && !S->err_count, "stamp_loop=locs refused (err %u)", S->err_msg.u8[2]);
        interrog = *(S->cur_cmd); iscmd = (SYNCCommand_t *)interrog->cmd;
        CHECK(iscmd->stamp_loop == locs, "stamp_loop=locs resolved to %p", (void *)iscmd->stamp_loop);
        interrog->build_flags.build_complete = 1;
        for( d = 0 ; d < NDEV ; d++ ) iscmd->transducer[d].delay_vals = &iscmd->device_delays[d];

        /* the tree, wired as the build leaves it */
        passes->child = locs; locs->child = interrog;
        interrog->exec_next = gate;
        gate->cmd_type = CONDITIONAL_CMD; gate->num_conds = 1; gate->parent = locs;
        gate->cond[0].cond_type = RELATIONAL_COND; gate->cond[0].cond_operator = NOT_EQUALS;
        gate->cond[0].lval_dtype = COND_VAL_PTR; gate->cond[0].lval.val_ptr = &S->cond_vals[FIRE];
        gate->cond[0].rval_dtype = COND_VAL; gate->cond[0].rval.u32 = 0;
        gate->child = treat; gate->exec_next = idle;
        treat->exec_next = idle->exec_next = locs; locs->exec_next = passes;
        tscmd->nuc_ref.pd_loop = locs;
        for( d = 0 ; d < NDEV ; d++ ){
            tscmd->transducer[d].set_pd_from_memidx = 1;
            tscmd->device_delays[d].pd_loop = locs;
        }

        memset(&em,0,sizeof em);
        em.u16[3] = PASSES_ID;
        S->pld.is_set.steering_locations = 1; S->pld.focal_location_count = 5 + K*N;
        for( run = 0, base = 0 ; base <= 5 ; base += 5, run++ ){
            CHECK(setPartitions(K,N,base,0) && !S->err_count, "stamp: partitions at base %u", base);
            passes->loop.current_idx = passes->loop.next_idx = 0;
            locs->loop.current_idx = locs->loop.next_idx = 0;
            S->dproc_stamp_count = 7 + run;                         /* left by an earlier run */
            S->cond_vals[FIRE].u32 = 0;
            S->ctrl.cmds_are_active = 1;
            clearErr();
            CHECK(executeSpecifiedCommand_f(S,&em) && !S->err_count, "run start failed (err %u)", S->err_msg.u8[2]);
            for( f = 0 ; f < FRAMES ; f++ ){
                int fire = ( f % 3 ) != 1;                          /* every third frame withheld */
                CHECK(*(S->cur_cmd) == interrog, "frame %u: armed %p, not the interrogation", f, (void *)*(S->cur_cmd));
                memset(&h,0,sizeof h);
                h.steering_loc.x = 1.0f; h.steering_loc.y = 2.0f; h.steering_loc.z = 3.0f;   /* as armed */
                stampDprocHeader_f(S, iscmd, &h);
                CHECK(h.stamp_flags == DPROC_STAMP_FLAG_SET && h.stamp_loop_idx == f % N && h.stamp_count == f + 1
                      && !h.stamp_reserved,
                      "base %u frame %u: stamped flags %u idx %u count %u, want %u %u", base, f, h.stamp_flags,
                      h.stamp_loop_idx, h.stamp_count, f % N, f + 1);
                /* the host's reply: a partition and the FIRE decision, on one resume */
                k = ( f + base ) % K;
                CHECK(resume(1,(uint8_t)k), "frame %u resume", f);
                S->cond_vals[FIRE].u32 = (uint32_t)fire;
                CHECK(boundary(interrog) == 1 && !S->err_count, "frame %u: interrogation boundary (err %u)", f, S->err_msg.u8[2]);
                if ( fire ){
                    CHECK(*(S->cur_cmd) == treat, "frame %u: FIRE set, treat not armed", f);
                    CHECK(S->ctrl.cur_steering_idx == base + k*N + h.stamp_loop_idx && firedRow(tscmd) == S->ctrl.cur_steering_idx,
                          "base %u frame %u: treat fired row %u, stamp says %u", base, f, S->ctrl.cur_steering_idx, base + k*N + h.stamp_loop_idx);
                } else {
                    CHECK(*(S->cur_cmd) == idle, "frame %u: withheld, idle not armed", f);
                    memset(&h,0,sizeof h);
                    stampDprocHeader_f(S, (SYNCCommand_t *)idle->cmd, &h);
                    CHECK(!h.stamp_flags && !h.stamp_loop_idx && !h.stamp_count && S->dproc_stamp_count == f + 1,
                          "an unstamped command stamped");
                }
                S->cond_vals[FIRE].u32 = 0;
                CHECK(boundary(*(S->cur_cmd)) == 1 && !S->err_count, "frame %u: second boundary (err %u)", f, S->err_msg.u8[2]);
            }
            CHECK(passes->loop.current_idx == ( FRAMES - 1 ) / N, "passes at %u after %u frames", passes->loop.current_idx, FRAMES);
        }

        /* board data ops 6/7 write the same bytes (cav-detect counters in steering_loc): a
         * stamped command running either sends its result unstamped, the op's values intact */
        {
            static uint8_t ops[2];
            uint32_t before = S->dproc_stamp_count;
            S->rcv->per_board_funcs = calloc(MAX_DATA_PROC_FUNCTION_COUNT, sizeof(*S->rcv->per_board_funcs));
            S->rcv->per_board_funcs[3] = &perBoardDataProc3_f;
            S->rcv->per_board_funcs[6] = &perBoardDataProc6_f;
            S->rcv->per_board_funcs[7] = &perBoardDataProc7_f;
            iscmd->per_board_func_list = ops; iscmd->num_per_board_data_proc_ops = 2;
            for( d = 6 ; d <= 7 ; d++ ){
                ops[0] = 3; ops[1] = (uint8_t)d;
                memset(&h,0,sizeof h);
                h.steering_loc.x = 4.0f; h.steering_loc.y = 5.0f; h.steering_loc.z = 6.0f;
                stampDprocHeader_f(S, iscmd, &h);
                CHECK(!h.stamp_flags && h.steering_loc.x == 4.0f && h.steering_loc.y == 5.0f && h.steering_loc.z == 6.0f
                      && S->dproc_stamp_count == before, "op %u: stamped over the op's steering_loc", d);
            }
            ops[1] = 3;                                             /* op 3 alone: stamped */
            memset(&h,0,sizeof h);
            stampDprocHeader_f(S, iscmd, &h);
            CHECK(h.stamp_flags == DPROC_STAMP_FLAG_SET && h.stamp_count == before + 1, "op 3 blocked the stamp");
            iscmd->per_board_func_list = NULL; iscmd->num_per_board_data_proc_ops = 0;
            free(S->rcv->per_board_funcs); S->rcv->per_board_funcs = NULL;
        }
        CHECK(setPartitions(0,0,0,0), "clear");
        S->ctrl.cmds_are_active = 0;
    }

    printf("partition_harness: OK\n");
    return 0;
}
