/* ============================================================================
 * FRANKEN-AO: REAL FREESTANDING KERNEL MAIN (kmain.c)
 * ============================================================================
 * Zero C runtime. Zero stdio. Runs directly on bare metal CPU via GRUB ISO.
 * Writes directly to physical VGA Hardware Memory at 0xB8000.
 * ============================================================================ */

#include "franken_core.h"

// Hardware VGA Memory Address
static uint16_t* const HARDWARE_VGA_BUFFER = (uint16_t*) 0xB8000;
static size_t terminal_row = 0;
static size_t terminal_column = 0;
static uint8_t terminal_color = 0;

static inline uint8_t make_vga_color(VGAColor fg, VGAColor bg) {
    return fg | (bg << 4);
}

static inline uint16_t make_vga_entry(unsigned char uc, uint8_t color) {
    return (uint16_t) uc | ((uint16_t) color << 8);
}

void k_vga_freestanding_init(void) {
    terminal_row = 0;
    terminal_column = 0;
    terminal_color = make_vga_color(VGA_LIGHT_CYAN, VGA_BLACK);

    for (size_t y = 0; y < VGA_HEIGHT; y++) {
        for (size_t x = 0; x < VGA_WIDTH; x++) {
            const size_t index = y * VGA_WIDTH + x;
            HARDWARE_VGA_BUFFER[index] = make_vga_entry(' ', terminal_color);
        }
    }
}

void k_vga_freestanding_puts(const char* data, uint8_t color) {
    for (size_t i = 0; data[i] != '\0'; i++) {
        char c = data[i];
        if (c == '\n') {
            terminal_column = 0;
            if (++terminal_row == VGA_HEIGHT) terminal_row = 0;
            continue;
        }
        const size_t index = terminal_row * VGA_WIDTH + terminal_column;
        HARDWARE_VGA_BUFFER[index] = make_vga_entry(c, color);
        if (++terminal_column == VGA_WIDTH) {
            terminal_column = 0;
            if (++terminal_row == VGA_HEIGHT) terminal_row = 0;
        }
    }
}

// REAL Bare-Metal Kernel Entry point called directly by boot.s
void kmain(void) __attribute__((no_stack_protector));

void kmain(void) {
    k_vga_freestanding_init();

    uint8_t header_col = make_vga_color(VGA_BLACK, VGA_LIGHT_CYAN);
    uint8_t cyan_col   = make_vga_color(VGA_LIGHT_CYAN, VGA_BLACK);
    uint8_t green_col  = make_vga_color(VGA_LIGHT_GREEN, VGA_BLACK);
    uint8_t yellow_col = make_vga_color(VGA_YELLOW, VGA_BLACK);

    k_vga_freestanding_puts("================================================================================\n", cyan_col);
    k_vga_freestanding_puts("=== [FRANKEN-AO] REAL BARE-METAL MULTI-MICROKERNEL ISO KERNEL v1.0.0 =========\n", header_col);
    k_vga_freestanding_puts("================================================================================\n", cyan_col);

    k_vga_freestanding_puts("[HARDWARE] CPU booted in Protected Mode via GRUB Multiboot2 Header.\n", green_col);
    k_vga_freestanding_puts("[HARDWARE] VGA Framebuffer Memory Mapped directly at 0xB8000.\n", green_col);
    k_vga_freestanding_puts("[KERNEL]   Zero Linux Kernel • Zero Glibc • Zero POSIX Syscalls.\n", yellow_col);
    k_vga_freestanding_puts("--------------------------------------------------------------------------------\n", cyan_col);

    FrankenOSState state;
    franken_os_init(&state);

    k_vga_freestanding_puts("[MICROKERNEL] MK-1 Tensor Matrix Engine:   ACTIVE\n", green_col);
    k_vga_freestanding_puts("[MICROKERNEL] MK-2 KV-Attention Scheduler: ACTIVE\n", green_col);
    k_vga_freestanding_puts("[MICROKERNEL] MK-3 Synapse Ring Bus IPC:   ACTIVE\n", green_col);
    k_vga_freestanding_puts("--------------------------------------------------------------------------------\n", cyan_col);

    k_vga_freestanding_puts("[HUD] Handing the screen to the native HUD.\n", yellow_col);

    /* The HUD owns the display from here: it draws its own frames to VGA
     * memory and polls the PS/2 keyboard. It does not return. */
    franken_hud_main();

    /* Unreachable; kept so the kernel halts safely if the HUD ever exits. */
    while (1) {
        __asm__ __volatile__("hlt");
    }
}
