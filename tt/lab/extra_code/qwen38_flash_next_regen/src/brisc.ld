/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : {
        *(.text.entry)
        brisc_entry_end = .;
        /* The ARC firmware writes its kernel throttle state to L1 0x10 to 0x1F on every Tensix, at any time. */
        . = 0x20;
        *(.text*)
    }
    ASSERT(brisc_entry_end <= 0x10, "BRISC entry code reaches the ARC's L1 scratch at 0x10")
    .rodata : {
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    .bss : {
        *(.bss*)
        *(COMMON)
    }
}
