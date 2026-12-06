// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

.section .text.entry, "ax"
.global _start
.extern erisc_main

_start:
    li sp, 0xFFB02000
    call erisc_main
loop:
    j loop
