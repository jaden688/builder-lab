/* ============================================================================
 * FRANKEN-AO: BARE-METAL MULTIBOOT2 ASM ENTRY (boot.s)
 * ============================================================================
 * Standard GNU Assembler / NASM compatible multiboot2 header for booting
 * directly from UEFI / BIOS via GRUB or QEMU without an OS.
 * ============================================================================ */

.set ALIGN,    1<<0             /* align loaded modules on page boundaries */
.set MEMINFO,  1<<1             /* provide memory map */
.set FLAGS,    ALIGN | MEMINFO  /* this is the Multiboot 'flag' field */
.set MAGIC,    0x1BADB002       /* 'magic number' lets bootloader find the header */
.set CHECKSUM, -(MAGIC + FLAGS) /* checksum of magic, flags & checksum */

/* Multiboot header declaration */
.section .multiboot
.align 4
.long MAGIC
.long FLAGS
.long CHECKSUM

/* Allocating 16 KiB Kernel Stack */
.section .bss
.align 16
stack_bottom:
.skip 16384 # 16 KiB
stack_top:

/* Kernel Entry Point */
.section .text
.globl _start
_start:
    /* Set up stack pointer */
    movl $stack_top, %esp

    /* Call our C kernel main function */
    /* ELF, not PE: no leading underscore on C symbols. The `_kmain` this
       used to call is the Windows/PE convention and never resolves against
       an ELF object, which is why a Multiboot link was impossible before. */
    call kmain

    /* Disable interrupts and halt CPU if kernel returns */
    cli
1:  hlt
    jmp 1b
