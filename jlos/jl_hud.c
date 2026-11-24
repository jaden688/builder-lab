/* ============================================================================
 * JL OS: NATIVE BARE-METAL HUD  (hud.c)
 * ============================================================================
 * The frontend an OS that boots from ISO is actually allowed to have.
 *
 * A kernel cannot run a browser. Node, Vite and node_modules do not exist on
 * bare metal, so a React dashboard can only ever run on a host machine looking
 * at nothing -- which is why the metrics it displayed had to be invented. This
 * draws the interface directly to VGA memory instead, reads a real PS/2
 * keyboard, and reports numbers read from the CPU timestamp counter. Under
 * QEMU these are guest-visible cycles, not physical-hardware timings.
 *
 *   frontend        direct writes to 0xB8000, double buffered
 *   input           PS/2 controller, port 0x60, scancode set 1
 *   telemetry       RDTSC cycle counts around the real NHIT path -- not rand()
 *   dependencies    none. no libc, no runtime, no npm.
 * ============================================================================ */

#include "jl_core.h"
#include "nhit.h"
#include "nhit_weights.h"
#include "pic_pit.h"

/* ------------------------------------------------------------------ ports -- */

static inline uint8_t inb(uint16_t port) {
    uint8_t v;
    __asm__ __volatile__("inb %1, %0" : "=a"(v) : "Nd"(port));
    return v;
}

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ __volatile__("outb %0, %1" : : "a"(val), "Nd"(port));
}

/* Read the CPU timestamp counter. On QEMU this measures guest-visible cycles;
 * on physical hardware it reads the processor's TSC directly. */
static inline uint64_t rdtsc(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

/* ---------------------------------------------------------------- screen -- */

static uint16_t backbuf[VGA_WIDTH * VGA_HEIGHT];

static inline uint16_t cell(char c, uint8_t fg, uint8_t bg) {
    return (uint16_t)(unsigned char)c | ((uint16_t)(fg | (bg << 4)) << 8);
}

static void hud_clear(uint8_t bg) {
    for (size_t i = 0; i < VGA_WIDTH * VGA_HEIGHT; i++)
        backbuf[i] = cell(' ', VGA_LIGHT_GREY, bg);
}

static void hud_flip(void) {
    volatile uint16_t *vga = VGA_MEMORY;
    for (size_t i = 0; i < VGA_WIDTH * VGA_HEIGHT; i++) vga[i] = backbuf[i];
}

static void put_at(size_t x, size_t y, char c, uint8_t fg, uint8_t bg) {
    if (x >= VGA_WIDTH || y >= VGA_HEIGHT) return;
    backbuf[y * VGA_WIDTH + x] = cell(c, fg, bg);
}

static size_t draw(size_t x, size_t y, const char *s, uint8_t fg, uint8_t bg) {
    size_t i = 0;
    for (; s[i]; i++) put_at(x + i, y, s[i], fg, bg);
    return i;
}

/* Single-line box drawing using CP437 glyphs already present in VGA font. */
static void draw_box(size_t x, size_t y, size_t w, size_t h,
                     const char *title, uint8_t fg, uint8_t bg) {
    for (size_t i = 1; i < w - 1; i++) {
        put_at(x + i, y, (char)0xC4, fg, bg);
        put_at(x + i, y + h - 1, (char)0xC4, fg, bg);
    }
    for (size_t j = 1; j < h - 1; j++) {
        put_at(x, y + j, (char)0xB3, fg, bg);
        put_at(x + w - 1, y + j, (char)0xB3, fg, bg);
    }
    put_at(x, y, (char)0xDA, fg, bg);
    put_at(x + w - 1, y, (char)0xBF, fg, bg);
    put_at(x, y + h - 1, (char)0xC0, fg, bg);
    put_at(x + w - 1, y + h - 1, (char)0xD9, fg, bg);
    if (title) draw(x + 2, y, title, VGA_WHITE, bg);
}

/* ------------------------------------------------------------- formatting -- */

/* Bitwise 64-bit long division. A 32-bit target lowers `uint64_t / 10` to a
 * libgcc call (__udivdi3), which -nostdlib does not provide; doing it by hand
 * with shifts and 32-bit compares keeps the kernel free of libgcc entirely.
 * `d` is small here (10), so the running remainder never overflows 32 bits. */
static uint64_t u64_divmod(uint64_t n, uint32_t d, uint32_t *rem) {
    uint64_t q = 0;
    uint32_t r = 0;
    for (int i = 63; i >= 0; i--) {
        r = (r << 1) | (uint32_t)((n >> i) & 1u);
        if (r >= d) { r -= d; q |= (uint64_t)1 << i; }
    }
    *rem = r;
    return q;
}

static size_t utoa(uint64_t v, char *out) {
    char tmp[24];
    size_t n = 0;
    uint32_t digit;
    if (v == 0) tmp[n++] = '0';
    while (v) { v = u64_divmod(v, 10, &digit); tmp[n++] = (char)('0' + digit); }
    for (size_t i = 0; i < n; i++) out[i] = tmp[n - 1 - i];
    out[n] = '\0';
    return n;
}

/* ------------------------------------------------------------- ps/2 input -- */

static const char SCANCODE_ASCII[128] = {
    0,  27, '1','2','3','4','5','6','7','8','9','0','-','=', '\b',
    '\t','q','w','e','r','t','y','u','i','o','p','[',']','\n',
    0,  'a','s','d','f','g','h','j','k','l',';','\'','`',
    0,  '\\','z','x','c','v','b','n','m',',','.','/', 0, '*',
    0,  ' ',
};

/* --------------------------------------------------------------- workload -- */

/* NHIT, not GEMM. Integer only -- no float touches this path, so the kernel
 * needs no FPU state and no libgcc soft-float.
 *
 * The prompt drives it: its bytes become the INT8 activation vector on the
 * ring, so different input does different work and yields a different result.
 * Three ring kernels are applied in sequence with ReLU between them. */
#define NHIT_DEPTH 3

static uint64_t run_nhit(const char *prompt, uint32_t len,
                         uint32_t *checksum, uint32_t *decision) {
    static int8_t in[NHIT_N];
    static int8_t out[NHIT_N];
    static NhitKernel kernels[NHIT_DEPTH];

    for (uint32_t i = 0; i < NHIT_N; i++) {
        uint32_t b = len ? (uint8_t)prompt[i % len] : 1u;
        in[i] = (int8_t)((int32_t)((b * 37u + i * 11u) & 0x7Fu) - 64);
    }

    /* Copy the embedded INT4 coefficients into the NHIT kernels. Their training provenance is not established in this recovered tree. */
    for (uint32_t d = 0; d < NHIT_DEPTH; d++) {
        kernels[d].shift = NHIT_TRAINED_SHIFT[d];
        for (uint32_t t = 0; t < NHIT_PACKED_BYTES; t++)
            kernels[d].taps[t] = NHIT_TRAINED_TAPS[d][t];
    }

    uint64_t t0 = rdtsc();
    nhit_stack(kernels, NHIT_DEPTH, in, out);
    uint64_t t1 = rdtsc();

    uint32_t sum = 0;
    for (uint32_t i = 0; i < NHIT_N; i++) sum += (uint32_t)(uint8_t)out[i];
    *checksum = sum & 0xFFFFu;
    *decision = nhit_argmax(out, NHIT_N);
    return t1 - t0;
}

/* -------------------------------------------------------- native command line -- */

#define COMMAND_MAX 56
#define REPLY_MAX   72

static char last_reply[REPLY_MAX + 1];
static uint64_t command_count;
static uint8_t shift_down;

static char shifted_char(uint8_t sc, char plain) {
    if (plain >= 'a' && plain <= 'z') return (char)(plain - 'a' + 'A');
    switch (sc) {
        case 2: return '!'; case 3: return '@'; case 4: return '#';
        case 5: return '$'; case 6: return '%'; case 7: return '^';
        case 8: return '&'; case 9: return '*'; case 10: return '(';
        case 11: return ')'; case 12: return '_'; case 13: return '+';
        case 26: return '{'; case 27: return '}'; case 39: return ':';
        case 40: return '"'; case 41: return '~'; case 43: return '|';
        case 51: return '<'; case 52: return '>'; case 53: return '?';
        default: return plain;
    }
}

/* Track shift release as well as key-down; upper-case and calculator operators
 * should work on a real keyboard and through QEMU's PS/2 keyboard device. */
static char command_key_poll(void) {
    if (!(inb(0x64) & 1)) return 0;
    uint8_t sc = inb(0x60);
    if (sc == 0x2A || sc == 0x36) { shift_down = 1; return 0; }
    if (sc == 0xAA || sc == 0xB6) { shift_down = 0; return 0; }
    if (sc & 0x80) return 0;
    if (sc >= 128) return 0;
    char c = SCANCODE_ASCII[sc];
    return shift_down ? shifted_char(sc, c) : c;
}

static int ascii_lower(int c) {
    return (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c;
}

static int command_is(const char *line, const char *name) {
    size_t i = 0;
    while (name[i] && line[i] && ascii_lower(line[i]) == name[i]) i++;
    return name[i] == '\0' && (line[i] == '\0' || line[i] == ' ');
}

static const char *command_args(const char *line) {
    while (*line && *line != ' ') line++;
    while (*line == ' ') line++;
    return line;
}

static size_t append_text(char *out, size_t at, const char *text) {
    while (text[0] && at < REPLY_MAX) out[at++] = *text++;
    out[at] = '\0';
    return at;
}

static void reply_signed(const char *label, int64_t value) {
    size_t n = append_text(last_reply, 0, label);
    uint64_t mag;
    if (value < 0) {
        last_reply[n++] = '-';
        mag = (uint64_t)(-(value + 1)) + 1u;
    } else {
        mag = (uint64_t)value;
    }
    utoa(mag, last_reply + n);
}

static const char *skip_spaces(const char *p) {
    while (*p == ' ') p++;
    return p;
}

static int parse_i32(const char **cursor, int32_t *out) {
    const char *p = skip_spaces(*cursor);
    int negative = 0;
    uint64_t value = 0;
    uint64_t limit;
    if (*p == '-') { negative = 1; p++; }
    else if (*p == '+') p++;
    if (*p < '0' || *p > '9') return 0;
    limit = negative ? 2147483648ull : 2147483647ull;
    while (*p >= '0' && *p <= '9') {
        uint32_t digit = (uint32_t)(*p++ - '0');
        if (value > (limit - digit) / 10u) return 0;
        value = value * 10u + digit;
    }
    *out = negative
        ? (value == 2147483648ull ? (int32_t)(-2147483647 - 1) : -(int32_t)value)
        : (int32_t)value;
    *cursor = p;
    return 1;
}

static void run_calculator(const char *args) {
    int32_t a, b;
    char op;
    int64_t result;
    const char *p = args;
    if (!parse_i32(&p, &a)) { append_text(last_reply, 0, "usage: calc 12 * 4"); return; }
    p = skip_spaces(p);
    op = *p++;
    p = skip_spaces(p);
    if ((op != '+' && op != '-' && op != '*' && op != '/') || !parse_i32(&p, &b) || *skip_spaces(p)) {
        append_text(last_reply, 0, "usage: calc 12 * 4"); return;
    }
    if (op == '+') result = (int64_t)a + b;
    else if (op == '-') result = (int64_t)a - b;
    else if (op == '*') result = (int64_t)a * b;
    else if (!b) { append_text(last_reply, 0, "cannot divide by zero"); return; }
    else if (a == (-2147483647 - 1) && b == -1) result = 2147483648ll;
    else result = a / b;
    reply_signed("= ", result);
}

static void execute_command(const char *line, uint64_t *runs,
                            uint64_t *last_cycles, uint32_t *checksum,
                            uint32_t *decision) {
    const char *args;
    last_reply[0] = '\0';
    command_count++;

    if (command_is(line, "help")) {
        append_text(last_reply, 0, "help status uptime echo calc nhit clear");
    } else if (command_is(line, "status")) {
        append_text(last_reply, 0, "JL/OS i386 | PS/2 | NHIT ready | no text model");
    } else if (command_is(line, "uptime")) {
        size_t n = append_text(last_reply, 0, "uptime: ");
        n += utoa(timer_get_uptime_sec(), last_reply + n);
        append_text(last_reply, n, " sec");
    } else if (command_is(line, "echo")) {
        args = command_args(line);
        if (!*args) append_text(last_reply, 0, "usage: echo words");
        else append_text(last_reply, 0, args);
    } else if (command_is(line, "calc")) {
        run_calculator(command_args(line));
    } else if (command_is(line, "nhit")) {
        args = command_args(line);
        if (!*args) append_text(last_reply, 0, "usage: nhit text to process");
        else {
            uint32_t len = 0;
            while (args[len] && len < COMMAND_MAX) len++;
            *last_cycles = run_nhit(args, len, checksum, decision);
            (*runs)++;
            size_t n = append_text(last_reply, 0, "NHIT index=");
            n += utoa(*decision, last_reply + n);
            n = append_text(last_reply, n, " checksum=");
            utoa(*checksum, last_reply + n);
        }
    } else if (command_is(line, "clear")) {
        last_reply[0] = '\0';
    } else {
        append_text(last_reply, 0, "unknown command; type help");
    }
}

/* -------------------------------------------------------------------- hud -- */

void jl_hud_main(void) {
    const uint8_t BG = VGA_BLUE;
    char line[COMMAND_MAX + 1] = {0};
    char previous[COMMAND_MAX + 1] = {0};
    uint32_t llen = 0;
    uint64_t frames = 0, runs = 0, last_cycles = 0;
    uint32_t checksum = 0, decision = 0;
    char buf[32];

    append_text(last_reply, 0, "type help to list commands");
    for (;;) {
        char c = command_key_poll();
        if (c == '\n') {
            if (llen) {
                size_t i;
                for (i = 0; i < llen; i++) previous[i] = line[i];
                previous[llen] = '\0';
                execute_command(line, &runs, &last_cycles, &checksum, &decision);
                line[0] = '\0';
                llen = 0;
            }
        } else if (c == '\b') {
            if (llen) line[--llen] = '\0';
        } else if (c >= ' ' && c < 127 && llen < COMMAND_MAX) {
            line[llen++] = c;
            line[llen] = '\0';
        }

        hud_clear(BG);
        draw(2, 0, "JL/OS   native command line", VGA_LIGHT_CYAN, BG);
        draw(38, 0, "UPTIME:", VGA_LIGHT_GREY, BG);
        utoa(timer_get_uptime_sec(), buf);
        size_t ulen = draw(46, 0, buf, VGA_YELLOW, BG);
        draw(46 + ulen, 0, "s", VGA_YELLOW, BG);

        draw_box(1, 2, 46, 9, " SYSTEM ", VGA_LIGHT_CYAN, BG);
        draw(3, 4, "machine", VGA_LIGHT_GREY, BG);
        draw(18, 4, "32-bit x86", VGA_LIGHT_GREEN, BG);
        draw(3, 6, "keyboard", VGA_LIGHT_GREY, BG);
        draw(18, 6, "PS/2", VGA_LIGHT_GREEN, BG);
        draw(3, 8, "commands", VGA_LIGHT_GREY, BG);
        utoa(command_count, buf); draw(18, 8, buf, VGA_LIGHT_GREEN, BG);

        draw_box(48, 2, 31, 9, " LAST NHIT ", VGA_LIGHT_CYAN, BG);
        draw(50, 3, "argmax idx", VGA_LIGHT_GREY, BG);
        if (runs) {
            utoa(decision, buf); draw(66, 3, buf, VGA_LIGHT_GREEN, BG);
        } else draw(66, 3, "--", VGA_DARK_GREY, BG);
        draw(50, 4, "cycles", VGA_LIGHT_GREY, BG);
        utoa(last_cycles, buf); draw(66, 4, buf, VGA_LIGHT_GREEN, BG);
        draw(50, 5, "NHIT runs", VGA_LIGHT_GREY, BG);
        utoa(runs, buf); draw(66, 5, buf, VGA_LIGHT_GREEN, BG);
        draw(50, 6, "checksum", VGA_LIGHT_GREY, BG);
        utoa(checksum, buf); draw(66, 6, buf, VGA_YELLOW, BG);
        draw(50, 7, "unpack cyc", VGA_LIGHT_GREY, BG);
        utoa(nhit_unpack_cycles, buf); draw(66, 7, buf, VGA_YELLOW, BG);
        draw(50, 8, "mac cyc", VGA_LIGHT_GREY, BG);
        utoa(nhit_mac_cycles, buf); draw(66, 8, buf, VGA_YELLOW, BG);
        draw(50, 9, "text model", VGA_LIGHT_GREY, BG);
        draw(66, 9, "none", VGA_LIGHT_RED, BG);

        draw_box(1, 11, 78, 6, " JL/OS SHELL ", VGA_LIGHT_CYAN, BG);
        draw(3, 12, "Native kernel commands. Type help for the command list.", VGA_LIGHT_GREY, BG);
        draw(3, 13, "jl> ", VGA_LIGHT_GREEN, BG);
        draw(7, 13, line, VGA_WHITE, BG);
        put_at(7 + llen, 13, (frames & 0x20) ? '_' : ' ', VGA_WHITE, BG);
        draw(3, 14, "last> ", VGA_DARK_GREY, BG);
        draw(9, 14, previous, VGA_DARK_GREY, BG);
        draw(3, 15, "> ", VGA_LIGHT_GREEN, BG);
        draw(5, 15, last_reply, VGA_LIGHT_CYAN, BG);

        draw(2, 19, "Commands: help status uptime echo calc nhit clear",
             VGA_LIGHT_GREY, BG);
        draw(2, 20, "Example: calc 12 * 4   |   nhit test", VGA_LIGHT_GREY, BG);
        draw(2, 22, "NHIT returns a numeric index; this kernel has no text model.",
             VGA_DARK_GREY, BG);
        draw(2, 24, "JL/OS :: custom bootloader :: native kernel :: PS/2 input",
             VGA_DARK_GREY, BG);

        hud_flip();
        frames++;
        for (volatile uint32_t d = 0; d < 200000u; d++) { }
    }
}
