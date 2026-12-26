/* Kernels that do the work of several of Quarkstar's small ones, for
 * q36_vulkan.c, which includes this file. A token has more than a thousand
 * dispatches that each wait for the one before, so fewer of them is the gain.
 * SPDX-License-Identifier: GPL-3.0-or-later */

static q36_vk_kernel vy_hc_in = Q36_VK_KERNEL("vulkan/vy_hc_in.spv", 4, 8, 12), vy_hc_out = Q36_VK_KERNEL("vulkan/vy_hc_out.spv", 5, 4, 20), vy_q8_down[8];

static q36_vk_kernel vy_q6[2][8], vy_q6_quant;
/* The last inputs quantized: for vy_q6, and for Q8_0 matrices of one row and of more. */
struct vy_input { const q36_gpu_tensor *x, *out; uint64_t offset, x_gen, out_gen; uint32_t width, tokens; };
static struct vy_input vy_q6_in, vy_q8_in[2];

static bool vy_setting(const char *name, bool otherwise) {
    const char *on = getenv(name);
    return on ? atoi(on) > 0 : otherwise;
}

static struct vy_input vy_input_now(const q36_gpu_tensor *x, const q36_gpu_tensor *out, uint32_t width, uint32_t tokens) {
    struct vy_input i = {.width = width, .tokens = tokens};
    i.x = q36_gpu_tensor_root(x, &i.offset);
    i.out = q36_gpu_tensor_root(out, NULL);
    if (i.x && i.out) i.x_gen = i.x->write_gen, i.out_gen = i.out->write_gen;
    return i;
}

static bool vy_input_same(const struct vy_input *a, const struct vy_input *b) {
    return a->x && a->out && a->x == b->x && a->out == b->out && a->offset == b->offset && a->x_gen == b->x_gen &&
           a->out_gen == b->out_gen && a->width == b->width && a->tokens == b->tokens;
}

/* A buffer goes. Another may get its address, and count its writes from 0 too. */
static void vy_inputs_forget(const q36_gpu_tensor *t) {
    struct vy_input *known[3] = {&vy_q6_in, &vy_q8_in[0], &vy_q8_in[1]};
    for (unsigned i = 0; i < 3; i++) if (known[i]->x == t || known[i]->out == t) known[i]->x = NULL;
}

/* VEYRA_ORDER=1, the default, records independent work together, which needs what VEYRA_ONCE does as well. */
bool q36_gpu_vy_order(void) { return vy_setting("VEYRA_ORDER", true); }
bool q36_gpu_vy_once(void) { return vy_setting("VEYRA_ONCE", true) || q36_gpu_vy_order(); }

/* Queries, keys and values of a layer quantize the same input. The first one is
 * enough, unless VEYRA_ONCE=0. True if out has the blocks of x already. */
static bool vy_q8_have(const q36_gpu_tensor *x, const q36_gpu_tensor *out, uint32_t width, uint32_t tokens) {
    const struct vy_input now = vy_input_now(x, out, width, tokens);
    return q36_gpu_vy_once() && vy_input_same(&vy_q8_in[tokens > 1], &now);
}
static void vy_q8_note(const q36_gpu_tensor *x, const q36_gpu_tensor *out, uint32_t width, uint32_t tokens) {
    vy_q8_in[tokens > 1] = vy_input_now(x, out, width, tokens);
}

static q36_gpu_tensor *vy_side[VY_SIDES];
static uint32_t vy_side_rows;

static void vy_fused_free(void) {
    for (unsigned i = 0; i < VY_SIDES; i++) {
        if (vy_side[i]) q36_vk_tensor_free_unlocked(vy_side[i]);
        vy_side[i] = NULL;
    }
    vy_side_rows = 0;
    memset(&vy_q6_in, 0, sizeof vy_q6_in);
    memset(vy_q8_in, 0, sizeof vy_q8_in);
    q36_vk_kernel_destroy(&vy_q6_quant);
    for (unsigned i = 0; i < 16; i++) q36_vk_kernel_destroy(&vy_q6[i / 8][i % 8]);
    q36_vk_kernel_destroy(&vy_hc_in);
    q36_vk_kernel_destroy(&vy_hc_out);
    for (unsigned i = 0; i < 8; i++) q36_vk_kernel_destroy(&vy_q8_down[i]);
}

/* A hyper-connection: norm, down to 260, and up again, for rows of 65536 bytes.
 * VEYRA_HC=1 replaces only the four small steps of single rows and gives the same bits.
 * VEYRA_HC=2, the default, also has a faster product for the matrix down. It adds in another
 * order, so generated and checked rows use it together. Gives 0 if the
 * hyper-connection is not of the kind these kernels know. */
int q36_gpu_vy_hc(const struct vy_hc *h, const void *map, uint64_t size, uint32_t tokens) {
    const char *setting = getenv("VEYRA_HC");
    const int level = setting ? atoi(setting) : 2;
    if (level < 1 || !tokens || tokens > (level == 1 ? 1u : 16u) || !q36_vk.ink_tiled || q36_vk.subgroup_size != 64) return 0;
    const uint64_t last = (uint64_t)(tokens - 1) * 65536;
    if (!q36_gpu_tensor_range_ok(h->residual, last, 32768) || !q36_gpu_tensor_range_ok(h->normalized, last, 32768) ||
        !q36_gpu_tensor_range_ok(h->packed, last, 9216) || !q36_gpu_tensor_range_ok(h->low, last, 260 * 4) ||
        !q36_gpu_tensor_range_ok(h->out, last, 8192) || !q36_gpu_tensor_range_ok(h->inject, last, 16)) return 0;
    const q36_gpu_tensor *norm = q36_vk_cached_range(map, size, h->norm, 32768), *down = q36_vk_cached_range(map, size, h->down, 260 * 8704);
    const q36_gpu_tensor *up = q36_vk_cached_range(map, size, h->up, 8192 * 272);
    if (!norm || !down || !up || down->qwen4_q8_packed || !up->qwen4_q8_packed) return 0;
    const q36_gpu_tensor *in[4] = {h->residual, norm, h->normalized, h->packed}, *mix[5] = {up, h->low, h->out, h->normalized, h->inject};
    const uint32_t strides[2] = {16384, 16384}, inject = 1;
    pthread_mutex_lock(&q36_vk_mu);
    vy_hc_in.wave = vy_hc_out.wave = 64;
    int ok = q36_vk_run_unlocked("vy_hc_in", &vy_hc_in, in, strides, sizeof strides, 4, tokens, 1);
    if (level == 1) {
        const q36_gpu_tensor *b[3] = {down, h->packed, h->low};
        const uint32_t p[4] = {8192, 260, 8704, 260};
        ok = ok && q36_vk_run_unlocked("vy_hc_down", &q36_vk.qwen4_q8_decode[4], b, p, sizeof p, 260, 1, 1);
    } else for (uint32_t first = 0; ok && first < tokens; first += 8) {
        const uint32_t n = tokens - first < 8 ? tokens - first : 8, p[5] = {8192, 260, 8704, 16384, 16384};
        q36_vk_kernel *k = &vy_q8_down[n - 1];
        if (!k->path) *k = Q36_VK_KERNEL("vulkan/vy_q8_down.spv", 3, 20, 4), k->tokens = n, k->wave = 64;
        const q36_gpu_tensor x = {.owner = h->packed, .offset = (uint64_t)first * 65536, .bytes = h->packed->bytes - (uint64_t)first * 65536};
        const q36_gpu_tensor y = {.owner = h->low, .offset = (uint64_t)first * 65536, .bytes = h->low->bytes - (uint64_t)first * 65536};
        const q36_gpu_tensor *b[3] = {down, &x, &y};
        ok = q36_vk_run_unlocked("vy_hc_down", k, b, p, sizeof p, 260, 1, 1);
    }
    ok = ok && q36_vk_run_unlocked("vy_hc_out", &vy_hc_out, mix, &inject, 4, 128, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* VEYRA_Q6=1, the default: Q6_K matrices of width 2048 for 1 to 8 rows of 65536 bytes with
 * vy_q6.comp, whose waves have one block of 256 columns each; 2: two blocks.
 * It adds whole numbers inside a block, where the kernels it replaces round, so
 * sums differ in the last bits. A row has the same bits in any batch. */
static uint32_t vy_q6_step(uint32_t type, uint32_t width, uint32_t tokens) {
    const char *on = getenv("VEYRA_Q6");
    const int step = on ? atoi(on) : 1;
    return (step == 1 || step == 2) && type == 14 && width == 2048 && tokens && tokens <= 8 && q36_vk.ink_tiled && q36_vk.subgroup_size == 64 ? (uint32_t)step : 0;
}

/* Quantizes rows for such a matrix. The blocks that every other kernel reads
 * are there too. Gives 0 if no such matrix follows. */
int q36_gpu_vy_q6_input(q36_gpu_tensor *out, const q36_gpu_tensor *x, uint32_t type, uint32_t width, uint32_t tokens) {
    if (!vy_q6_step(type, width, tokens)) return 0;
    const uint64_t last = (uint64_t)(tokens - 1) * 65536;
    if (!q36_gpu_tensor_range_ok(x, last, 8192) || !q36_gpu_tensor_range_ok(out, last, (1024 + 8 * 144) * 4)) return 0;
    const uint32_t push[3] = {2048, 8, tokens};
    const q36_gpu_tensor *b[3] = {x, out, x};
    pthread_mutex_lock(&q36_vk_mu);
    if (!vy_q6_quant.path) vy_q6_quant = Q36_VK_KERNEL("vulkan/vy_quant.spv", 3, 12, 2), vy_q6_quant.tokens = 2 + 256 * 14, vy_q6_quant.wave = 64;
    const int ok = q36_vk_run_unlocked("vy_quant", &vy_q6_quant, b, push, sizeof push, 8, tokens, 1);
    if (ok) vy_q6_in = vy_input_now(x, out, width, tokens);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Gives 0 if the matrix is not one for this kernel. More than 8 rows of a
 * checked block take it in pieces, so that they agree with generated ones. */
static int vy_q6_matmul(q36_gpu_tensor *out, const q36_gpu_tensor *x, q36_gpu_tensor *weights, uint64_t offset, uint32_t type, uint32_t width,
                        uint32_t rows, uint32_t tokens, uint32_t out_stride, const q36_gpu_tensor *prepared, bool verify) {
    if (verify && tokens > 8 && vy_q6_step(type, width, 8)) {
        for (uint32_t first = 0; first < tokens; first += 8) {
            const uint32_t n = tokens - first < 8 ? tokens - first : 8;
            const uint64_t from = (uint64_t)first * out_stride, at = (uint64_t)first * 65536;
            if (!q36_gpu_tensor_range_ok(out, from, (uint64_t)(n - 1) * out_stride + (uint64_t)rows * 4) ||
                !q36_gpu_tensor_range_ok(x, at, (uint64_t)(n - 1) * 65536 + 8192)) return 0;
            q36_gpu_tensor y = {.owner = out, .offset = from, .bytes = (uint64_t)(n - 1) * out_stride + (uint64_t)rows * 4};
            const q36_gpu_tensor in = {.owner = (q36_gpu_tensor *)x, .offset = at, .bytes = (uint64_t)(n - 1) * 65536 + 8192};
            if (!vy_q6_matmul(&y, &in, weights, offset, type, width, rows, n, out_stride, NULL, true)) return 0;
        }
        return 1;
    }
    const uint32_t step = vy_q6_step(type, width, tokens);
    if (!step || !weights || !weights->interleaved_rows || !rows || rows % 64 || rows / 64 > 65535 || out_stride % 4) return 0;
    const uint64_t bytes = (uint64_t)rows * 1680;
    if (bytes > q36_vk.props.limits.maxStorageBufferRange || !q36_gpu_tensor_range_ok(weights, offset, bytes) ||
        !q36_gpu_tensor_range_ok(out, (uint64_t)(tokens - 1) * out_stride, (uint64_t)rows * 4)) return 0;
    const struct vy_input now = prepared ? vy_input_now(x, prepared, width, tokens) : (struct vy_input){0};
    if (!vy_input_same(&vy_q6_in, &now)) {
        if (!q36_vk.flash_batch_input) q36_vk.flash_batch_input = q36_gpu_tensor_alloc_uninitialized(2304u << 10);
        prepared = q36_vk.flash_batch_input;
        if (!prepared || !q36_gpu_vy_q6_input(q36_vk.flash_batch_input, x, type, width, tokens)) return 0;
    }
    const q36_gpu_tensor w = {.owner = weights, .offset = offset, .bytes = bytes};
    const q36_gpu_tensor *b[3] = {&w, prepared, out};
    const uint32_t push[3] = {16384, 1024, out_stride / 4};
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *k = &vy_q6[step - 1][tokens - 1];
    if (!k->path) *k = Q36_VK_KERNEL(step == 1 ? "vulkan/vy_q6_1.spv" : "vulkan/vy_q6_2.spv", 3, 12, 4), k->tokens = tokens, k->wave = 64;
    const int ok = q36_vk_run_unlocked("vy_q6", k, b, push, sizeof push, rows / 64, 1, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Buffers of their own for the shared expert and the packed inputs, rows of
 * 65536 bytes. The graph keeps several of its buffers in one row, and what
 * writes one of them would wait for what reads another. */
bool q36_gpu_vy_sides(q36_gpu_tensor *side[VY_SIDES], uint32_t tokens) {
    if (!tokens || tokens > 8) return false;
    if (tokens > vy_side_rows) {
        const uint32_t rows = tokens > 2 ? 8 : 2;
        q36_gpu_tensor *fresh[VY_SIDES];
        for (unsigned i = 0; i < VY_SIDES; i++) if (!(fresh[i] = q36_gpu_tensor_alloc_uninitialized((uint64_t)rows * 65536))) {
            while (i--) q36_gpu_tensor_free(fresh[i]);
            return false;
        }
        for (unsigned i = 0; i < VY_SIDES; i++) {
            q36_gpu_tensor_free(vy_side[i]);
            vy_side[i] = fresh[i];
        }
        vy_side_rows = rows;
    }
    memcpy(side, vy_side, sizeof vy_side);
    return true;
}

/* Quantizes the input of a Q8_0 matrix ahead of it, exactly as the product of
 * one row or of up to eight does, which then finds it done. */
int q36_gpu_vy_q8_input(const q36_gpu_tensor *x, uint32_t width, uint32_t tokens) {
    if (!q36_gpu_vy_once() || !tokens || tokens > 8 || q36_vk_qwen4_q8_shape(8, width) < 0) return 1; /* left to the product */
    q36_gpu_tensor **out = tokens > 1 ? &q36_vk.flash_batch_input : &q36_vk.stream_input;
    if (!*out && !(*out = q36_gpu_tensor_alloc_uninitialized(tokens > 1 ? 2304u << 10 : 131072))) return 0;
    if (vy_q8_have(x, *out, 8u << 16 | width, tokens)) return 1;
    const uint32_t p[8] = {20, width, 0, 0, tokens > 1 ? 3u : 0u, tokens > 1 ? width / 32 * 9 : 0, 8, 2};
    q36_gpu_tensor *t[6] = {*out, (q36_gpu_tensor *)x};
    if (!q36_gpu_qwen4_op_rows(t, p, (width + 255) / 256, tokens, true)) return 0;
    vy_q8_note(x, *out, 8u << 16 | width, tokens);
    return 1;
}

/* q36_gpu_qwen4_shared_q8 in two parts: its input, and gate and up. */
enum { VY_SHARED_STRIDE = 64 * 34, VY_SHARED_BYTES = 512 * VY_SHARED_STRIDE };
bool q36_gpu_vy_shared_ready(const void *map, uint64_t size, uint64_t gate, uint64_t up) {
    return q36_vk.ink_tiled && q36_vk_qwen4_q8_shape(8, 2048) >= 0 && q36_vk_cached_range(map, size, gate, VY_SHARED_BYTES) &&
           q36_vk_cached_range(map, size, up, VY_SHARED_BYTES);
}
int q36_gpu_vy_shared_input(q36_gpu_tensor *packed, const q36_gpu_tensor *x, uint32_t tokens) {
    const uint32_t p[8] = {20, 2048, 0, 0, tokens > 1 ? 3u : 0u, 64 * 9, 8, 2};
    q36_gpu_tensor *t[6] = {packed, (q36_gpu_tensor *)x};
    return q36_gpu_qwen4_op_rows(t, p, 8, tokens, true);
}
int q36_gpu_vy_shared(q36_gpu_tensor *out, const q36_gpu_tensor *packed, const void *map, uint64_t size, uint64_t gate, uint64_t up, uint32_t tokens) {
    const q36_gpu_tensor *b[4] = {q36_vk_cached_range(map, size, gate, VY_SHARED_BYTES), packed, out,
                                  q36_vk_cached_range(map, size, up, VY_SHARED_BYTES)};
    if (!b[0] || !b[3] || !tokens || !q36_gpu_tensor_range_ok(out, (uint64_t)(tokens - 1) * 65536, 2048) ||
        !q36_gpu_tensor_range_ok(packed, 0, (uint64_t)tokens * 64 * 36)) return 0;
    const uint32_t p[4] = {2048, 512, VY_SHARED_STRIDE, 16384};
    pthread_mutex_lock(&q36_vk_mu);
    const int ok = tokens == 2 ? q36_vk_run_unlocked("qwen4_shared_q8_pair", &q36_vk.qwen4_shared_q8_pair, b, p, 16, 128, 1, 1) :
                   tokens == 8 ? q36_vk_run_unlocked("qwen4_shared_q8", &q36_vk.qwen4_shared_q8[1], b, p, 16, 128, 1, 1) :
                                 q36_vk_run_unlocked("qwen4_shared_q8", &q36_vk.qwen4_shared_q8[0], b, p, 16, 512, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
