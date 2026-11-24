# ==============================================================================
# JL OS: BARE-METAL ISO BUILD SYSTEM (Makefile)
# ==============================================================================
# Compiles boot.s + kmain.c + jl_core.c into a freestanding kernel elf binary
# and packages it into a real bootable bootable ISO image (jl-os.iso) using GRUB.
# ==============================================================================

CC = gcc
AS = as
LD = ld

CFLAGS = -m32 -c -ffreestanding -O2 -Wall -Wextra -nostdlib -fno-builtin -fno-stack-protector
LDFLAGS = -m elf_i386 -T linker.ld
# 32-bit targets call libgcc helpers (__udivdi3/__umoddi3) for 64-bit
# division. -nostdlib drops them, so link the compiler's own libgcc.
LIBGCC =

all: jl-os.iso

boot.o: boot.s
	$(AS) --32 boot.s -o boot.o

nhit.o: nhit.c
	$(CC) $(CFLAGS) nhit.c -o nhit.o

jl_hud.o: jl_hud.c
	$(CC) $(CFLAGS) jl_hud.c -o jl_hud.o

kmain.o: kmain.c
	$(CC) $(CFLAGS) kmain.c -o kmain.o

jl_core.o: jl_core.c
	$(CC) $(CFLAGS) jl_core.c -o jl_core.o

jl_kernel.bin: boot.o kmain.o jl_hud.o nhit.o jl_core.o
	$(LD) $(LDFLAGS) boot.o kmain.o jl_hud.o nhit.o jl_core.o $(LIBGCC) -o jl_kernel.bin

jl-os.iso: jl_kernel.bin
	mkdir -p iso/boot/grub
	cp jl_kernel.bin iso/boot/jl_kernel.bin
	echo 'set timeout=0' > iso/boot/grub/grub.cfg
	echo 'set default=0' >> iso/boot/grub/grub.cfg
	echo 'menuentry "JL OS Microkernel OS" {' >> iso/boot/grub/grub.cfg
	echo '    multiboot /boot/jl_kernel.bin' >> iso/boot/grub/grub.cfg
	echo '    boot' >> iso/boot/grub/grub.cfg
	echo '}' >> iso/boot/grub/grub.cfg
	grub-mkrescue -o jl-os.iso iso

clean:
	rm -rf *.o *.bin iso jl-os.iso
