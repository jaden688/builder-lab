# ==============================================================================
# FRANKEN-AO: BARE-METAL ISO BUILD SYSTEM (Makefile)
# ==============================================================================
# Compiles boot.s + kmain.c + franken_core.c into a freestanding kernel elf binary
# and packages it into a real bootable bootable ISO image (franken-ao.iso) using GRUB.
# ==============================================================================

CC = gcc
AS = as
LD = ld

CFLAGS = -m32 -c -ffreestanding -O2 -Wall -Wextra -nostdlib -fno-builtin -fno-stack-protector
LDFLAGS = -m elf_i386 -T linker.ld
# 32-bit targets call libgcc helpers (__udivdi3/__umoddi3) for 64-bit
# division. -nostdlib drops them, so link the compiler's own libgcc.
LIBGCC =

all: franken-ao.iso

boot.o: boot.s
	$(AS) --32 boot.s -o boot.o

hud.o: hud.c
	$(CC) $(CFLAGS) hud.c -o hud.o

kmain.o: kmain.c
	$(CC) $(CFLAGS) kmain.c -o kmain.o

franken_core.o: franken_core.c
	$(CC) $(CFLAGS) franken_core.c -o franken_core.o

franken_kernel.bin: boot.o kmain.o hud.o franken_core.o
	$(LD) $(LDFLAGS) boot.o kmain.o hud.o franken_core.o $(LIBGCC) -o franken_kernel.bin

franken-ao.iso: franken_kernel.bin
	mkdir -p iso/boot/grub
	cp franken_kernel.bin iso/boot/franken_kernel.bin
	echo 'set timeout=0' > iso/boot/grub/grub.cfg
	echo 'set default=0' >> iso/boot/grub/grub.cfg
	echo 'menuentry "Franken-AO Microkernel OS" {' >> iso/boot/grub/grub.cfg
	echo '    multiboot /boot/franken_kernel.bin' >> iso/boot/grub/grub.cfg
	echo '    boot' >> iso/boot/grub/grub.cfg
	echo '}' >> iso/boot/grub/grub.cfg
	grub-mkrescue -o franken-ao.iso iso

clean:
	rm -rf *.o *.bin iso franken-ao.iso
