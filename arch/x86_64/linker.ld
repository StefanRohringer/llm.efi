ENTRY(_start)

SECTIONS
{
    . = 1M;
    _kernel_start = .;

    .text ALIGN(4K) : {
        _text_start = .;
        KEEP(*(.multiboot))
        *(.text.boot)
        *(.text .text.*)
        . = ALIGN(4K);
        _text_end = .;
    }

    .rodata ALIGN(4K) : {
        _rodata_start = .;
        *(.rodata .rodata.*)
        . = ALIGN(8);
        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*)))
        KEEP(*(.init_array))
        PROVIDE_HIDDEN(__init_array_end = .);
        . = ALIGN(4K);
        _rodata_end = .;
    }

    .data ALIGN(4K) : {
        _data_start = .;
        *(.data .data.*)
    }

    .bss ALIGN(4K) : {
        *(COMMON)
        *(.bss .bss.*)
        . = ALIGN(4K);
        _data_end = .;
    }

    . = ALIGN(4K);
    _kernel_end = .;

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment)
        *(.note.gnu.build-id)
    }
}
