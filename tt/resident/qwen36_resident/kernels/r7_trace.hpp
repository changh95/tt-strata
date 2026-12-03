// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// tt-strata P1 R7.1 (incident 2026-12-03 (2): the first 2-row verify step never finished): the hang probe through tt-metal's watcher.
// With TT_METAL_WATCHER=<s> every timeline mark also pushes 0xA <kernel 4 bits> <layer / iteration 12 bits> <mark 8 bits> to its core's
// watcher ring buffer (api/debug/ring_buffer.h:128; Blackhole: 32 entries a core, every RISC may push, each entry tagged with its
// processor); without the watcher it compiles to nothing (:131). The watcher log then shows, per core, the last marks each kernel
// passed (the ring) and the wait it is in (the waypoints, e.g. NSMW / CWFW).
#pragma once
#include "api/debug/ring_buffer.h"
// kernels: 1 mlp_hub, 2 streamer_writer, 3 streamer_reader, 4 streamer_compute, 5 its hc marks, 6 attn_leader_writer, 7 attn_leader_reader,
// 8 attn_worker_reader, 9 gdn_head_compute
#define R7_TRACE(k, l, i) \
    WATCHER_RING_BUFFER_PUSH((0xAu << 28) | ((uint32_t)(k) << 24) | (((uint32_t)(l) & 0xFFFu) << 8) | ((uint32_t)(i) & 0xFFu))
