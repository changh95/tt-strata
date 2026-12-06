/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = trisc_base;
    .text : {
        *(.text.entry)
        *(.text*)
    }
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
    ASSERT(SIZEOF(.bss) == 0, "TRISC images keep no zero-initialized variables")
    ASSERT(. <= trisc_base + trisc_bytes - 32, "TRISC image reaches its mailbox")
}
