// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

.section .text.entry, "ax"
.global _start
.extern trisc_main

_start:
    li sp, 0xFFB01000
    call trisc_main
loop:
    j loop
