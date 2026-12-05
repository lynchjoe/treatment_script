/* macOS only: Linux declarations the client needs to COMPILE for the host-side harnesses
 * (partition_harness.c). Nothing here works: the harnesses never call these, and the link
 * leaves them unresolved (-Wl,-undefined,dynamic_lookup). Force-included with -include. */
#pragma once
/* clang refuses __atomic_* on _Atomic-qualified ints; the harness is single-threaded */
#define _Atomic
#include <string.h>
#include <limits.h>
#include <sys/syslimits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#define TCP_QUICKACK 12
#define TCP_INFO_LINUX 11
#ifndef TCP_INFO
#define TCP_INFO 11
#endif
struct tcp_info { unsigned char tcpi_state, tcpi_ca_state, tcpi_retransmits, tcpi_probes, tcpi_backoff, tcpi_options; unsigned tcpi_rto, tcpi_ato, tcpi_snd_mss, tcpi_rcv_mss, tcpi_unacked, tcpi_sacked, tcpi_lost, tcpi_retrans, tcpi_fackets, tcpi_last_data_sent, tcpi_last_ack_sent, tcpi_last_data_recv, tcpi_last_ack_recv, tcpi_pmtu, tcpi_rcv_ssthresh, tcpi_rtt, tcpi_rttvar, tcpi_snd_ssthresh, tcpi_snd_cwnd, tcpi_advmss, tcpi_reordering, tcpi_rcv_rtt, tcpi_rcv_space, tcpi_total_retrans, tcpi_notsent_bytes; };
#include <pthread.h>
#include <fcntl.h>
typedef struct { unsigned long bits[4]; } cpu_set_t;
#define CPU_ZERO(s) memset((s),0,sizeof(cpu_set_t))
#define CPU_SET(c,s) ((s)->bits[(c)/64] |= 1ul<<((c)%64))
#define CPU_ISSET(c,s) (((s)->bits[(c)/64] >> ((c)%64)) & 1)
#define CPU_COUNT(s) 1
int sched_setaffinity(int, unsigned long, const cpu_set_t*);
int sched_getaffinity(int, unsigned long, cpu_set_t*);
int pthread_setaffinity_np(pthread_t, unsigned long, const cpu_set_t*);
#ifndef O_RSYNC
#define O_RSYNC 0
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef SOCK_NONBLOCK
#define SOCK_NONBLOCK 0
#endif
#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif
