ENTRY(switch_stub_entry)
SECTIONS {
    . = 0x028800;
    .text : {
        *(.text.entry)
        *(.text .text.*)
        *(.rodata .rodata.*)
    }
    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment*)
        *(.riscv.attributes*)
    }
}
