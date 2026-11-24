/* ============================================================================
 * FRANKEN-AO: BARE-METAL LINKER SCRIPT (linker.ld)
 * ============================================================================
 * Defines physical memory layout starting at 1MB (0x100000) for GRUB ISO boot.
 * ============================================================================ */

ENTRY(_start)

SECTIONS
{
    /* Begin loading at 1MB, traditional location for kernels */
    . = 1M;

    /* First put the multiboot header, as it is required to be put very early */
    .text BLOCK(4K) : ALIGN(4K)
    {
        *(.multiboot)
        *(.text)
    }

    /* Read-only data */
    .rodata BLOCK(4K) : ALIGN(4K)
    {
        *(.rodata)
    }

    /* Read-write data (initialized) */
    .data BLOCK(4K) : ALIGN(4K)
    {
        *(.data)
    }

    /* Read-write data (uninitialized) and stack */
    .bss BLOCK(4K) : ALIGN(4K)
    {
        *(COMMON)
        *(.bss)
    }
}
