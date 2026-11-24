/* ============================================================================
 * JL OS: BARE-METAL KERNEL IMPLEMENTATION
 * ============================================================================
 * Multi-Microkernel AI OS running directly without Linux or glibc.
 * ============================================================================ */

#include "jl_core.h"

static uint32_t vga_row = 0;
static uint32_t vga_col = 0;

uint8_t vga_entry_color(VGAColor fg, VGAColor bg) {
    return fg | (bg << 4);
}

uint16_t vga_entry(unsigned char uc, uint8_t color) {
    return (uint16_t) uc | ((uint16_t) color << 8);
}

void k_vga_init(void) {
    vga_row = 0;
    vga_col = 0;
    k_vga_clear();
}

void k_vga_clear(void) {
    uint8_t color = vga_entry_color(VGA_LIGHT_GREY, VGA_BLACK);
    for (size_t y = 0; y < VGA_HEIGHT; y++) {
        for (size_t x = 0; x < VGA_WIDTH; x++) {
            const size_t index = y * VGA_WIDTH + x;
            VGA_MEMORY[index] = vga_entry(' ', color);
        }
    }
}

void k_vga_putc(char c, uint8_t color) {
    (void)c;
    (void)color;
}

void k_vga_puts(const char* str, uint8_t color) {
    (void)str;
    (void)color;
}

void k_vga_draw_header(void) {
    vga_row = 0;
    vga_col = 0;
    uint8_t header_color = vga_entry_color(VGA_BLACK, VGA_LIGHT_CYAN);
    const char* title = "=== [JL OS] BARE-METAL MULTI-MICROKERNEL NEURAL OS v1.0 ===";
    
    for (size_t x = 0; x < VGA_WIDTH; x++) {
        VGA_MEMORY[x] = vga_entry(' ', header_color);
    }
    
    vga_col = (VGA_WIDTH - 64) / 2;
    for (size_t i = 0; title[i] != '\0'; i++) {
        VGA_MEMORY[vga_col++] = vga_entry(title[i], header_color);
    }
    vga_row = 2;
    vga_col = 0;
}

/* ============================================================================
 * HIGH-PERFORMANCE QUANTIZED INT4 MATRIX MULTIPLICATION (GEMM)
 * ============================================================================ */
void gemm_quantized_int4(const float* input, const QuantMatrix4* weight, float* output) {
    for (uint32_t r = 0; r < MATRIX_ROWS; r++) {
        float sum = 0.0f;
        const QuantBlock4* block = &weight->blocks[r];
        float scale = block->scale;
        
        for (uint32_t c = 0; c < VECTOR_DIM; c += 2) {
            uint8_t packed = block->qweight[c / 2];
            int8_t w0 = (packed & 0x0F) - 8;
            int8_t w1 = ((packed >> 4) & 0x0F) - 8;
            
            sum += input[c] * ((float)w0 * scale);
            sum += input[c + 1] * ((float)w1 * scale);
        }
        output[r] = sum;
    }
}


void jl_os_init(JlOsState* state) {
    state->nodes[0].id = MK_TENSOR_CORE;
    state->nodes[0].name = "MK-1 Tensor Engine";
    state->nodes[0].load_pct = 18;
    state->nodes[0].active_tasks = 4;

    state->nodes[1].id = MK_ATTN_SCHED;
    state->nodes[1].name = "MK-2 KV-Attention";
    state->nodes[1].load_pct = 25;
    state->nodes[1].active_tasks = 2;

    state->nodes[2].id = MK_SYNAPSE_BUS;
    state->nodes[2].name = "MK-3 Synapse Ring";
    state->nodes[2].load_pct = 12;
    state->nodes[2].active_tasks = 6;

    state->bus.head = 0;
    state->bus.tail = 0;
    state->bus.total_dispatches = 0;
    state->total_tokens_generated = 0;
    state->tps_rate = 192;
}

void jl_dispatch_ipc(JlOsState* state, MicrokernelID sender, MicrokernelID receiver, uint32_t opcode, float* payload) {
    (void)payload;
    IPCRingBus* bus = &state->bus;
    IPCMessage* msg = &bus->buffer[bus->head];
    msg->msg_id = bus->total_dispatches++;
    msg->sender = sender;
    msg->receiver = receiver;
    msg->opcode = opcode;
    
    bus->head = (bus->head + 1) % IPC_RING_SIZE;
    state->nodes[sender].ops_executed++;
    state->nodes[receiver].ops_executed++;
}

/* This legacy entry point has no language model or tokenizer behind it.
 * Report that directly instead of inventing a token or IPC activity. */
void jl_inference_step(JlOsState* state, char* out_token) {
    static const char status[] = "NO_TEXT_MODEL";
    size_t i = 0;
    (void)state;
    while (status[i]) {
        out_token[i] = status[i];
        i++;
    }
    out_token[i] = '\0';
}
