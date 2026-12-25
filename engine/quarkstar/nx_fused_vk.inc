/* Kernels that do the work of several of Quarkstar's small ones, for
 * q36_vulkan.c, which includes this file. A token has more than a thousand
 * dispatches that each wait for the one before, so fewer of them is the gain.
 * SPDX-License-Identifier: GPL-3.0-or-later */

static q36_vk_kernel nx_hc_in = Q36_VK_KERNEL("vulkan/nx_hc_in.spv", 4, 8, 12), nx_hc_out = Q36_VK_KERNEL("vulkan/nx_hc_out.spv", 5, 4, 20), nx_q8_down[8];

static q36_vk_kernel nx_q6[2][8], nx_q6_quant;
/* The last inputs quantized: for nx_q6, and for Q8_0 matrices of one row and of more. */
struct nx_input { const q36_gpu_tensor *x, *out; uint64_t offset, x_gen, out_gen; uint32_t width, tokens; };
static struct nx_input nx_q6_in, nx_q8_in[2];

static bool nx_setting(const char *name, bool otherwise) {
    const char *on = getenv(name);
    return on ? atoi(on) > 0 : otherwise;
}

static struct nx_input nx_input_now(const q36_gpu_tensor *x, const q36_gpu_tensor *out, uint32_t width, uint32_t tokens) {
    struct nx_input i = {.width = width, .tokens = tokens};
    i.x = q36_gpu_tensor_root(x, &i.offset);
    i.out = q36_gpu_tensor_root(out, NULL);
    if (i.x && i.out) i.x_gen = i.x->write_gen, i.out_gen = i.out->write_gen;
    return i;
}

static bool nx_input_same(const struct nx_input *a, const struct nx_input *b) {
    return a->x && a->out && a->x == b->x && a->out == b->out && a->offset == b->offset && a->x_gen == b->x_gen &&
           a->out_gen == b->out_gen && a->width == b->width && a->tokens == b->tokens;
}

/* A buffer goes. Another may get its address, and count its writes from 0 too. */
static void nx_inputs_forget(const q36_gpu_tensor *t) {
    struct nx_input *known[3] = {&nx_q6_in, &nx_q8_in[0], &nx_q8_in[1]};
    for (unsigned i = 0; i < 3; i++) if (known[i]->x == t || known[i]->out == t) known[i]->x = NULL;
}

/* NX_ORDER=1, the default, records independent work together, which needs what NX_ONCE does as well. */
bool q36_gpu_nx_order(void) { return nx_setting("NX_ORDER", true); }
bool q36_gpu_nx_once(void) { return nx_setting("NX_ONCE", true) || q36_gpu_nx_order(); }

/* Queries, keys and values of a layer quantize the same input. The first one is
 * enough, unless NX_ONCE=0. True if out has the blocks of x already. */
static bool nx_q8_have(const q36_gpu_tensor *x, const q36_gpu_tensor *out, uint32_t width, uint32_t tokens) {
    const struct nx_input now = nx_input_now(x, out, width, tokens);
    return q36_gpu_nx_once() && nx_input_same(&nx_q8_in[tokens > 1], &now);
}
static void nx_q8_note(const q36_gpu_tensor *x, const q36_gpu_tensor *out, uint32_t width, uint32_t tokens) {
    nx_q8_in[tokens > 1] = nx_input_now(x, out, width, tokens);
}

static q36_gpu_tensor *nx_side[NX_SIDES];
static uint32_t nx_side_rows;

static void nx_fused_free(void) {
    for (unsigned i = 0; i < NX_SIDES; i++) {
        if (nx_side[i]) q36_vk_tensor_free_unlocked(nx_side[i]);
        nx_side[i] = NULL;
    }
    nx_side_rows = 0;
    memset(&nx_q6_in, 0, sizeof nx_q6_in);
    memset(nx_q8_in, 0, sizeof nx_q8_in);
    q36_vk_kernel_destroy(&nx_q6_quant);
    for (unsigned i = 0; i < 16; i++) q36_vk_kernel_destroy(&nx_q6[i / 8][i % 8]);
    q36_vk_kernel_destroy(&nx_hc_in);
    q36_vk_kernel_destroy(&nx_hc_out);
    for (unsigned i = 0; i < 8; i++) q36_vk_kernel_destroy(&nx_q8_down[i]);
}

/* A hyper-connection: norm, down to 260, and up again, for rows of 65536 bytes.
 * NX_HC=1 replaces only the four small steps of single rows and gives the same bits.
 * NX_HC=2, the default, also has a faster product for the matrix down. It adds in another
 * order, so generated and checked rows use it together. Gives 0 if the
 * hyper-connection is not of the kind these kernels know. */
int q36_gpu_nx_hc(const struct nx_hc *h, const void *map, uint64_t size, uint32_t tokens) {
    const char *setting = getenv("NX_HC");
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
    nx_hc_in.wave = nx_hc_out.wave = 64;
    int ok = q36_vk_run_unlocked("nx_hc_in", &nx_hc_in, in, strides, sizeof strides, 4, tokens, 1);
    if (level == 1) {
        const q36_gpu_tensor *b[3] = {down, h->packed, h->low};
        const uint32_t p[4] = {8192, 260, 8704, 260};
        ok = ok && q36_vk_run_unlocked("nx_hc_down", &q36_vk.qwen4_q8_decode[4], b, p, sizeof p, 260, 1, 1);
    } else for (uint32_t first = 0; ok && first < tokens; first += 8) {
        const uint32_t n = tokens - first < 8 ? tokens - first : 8, p[5] = {8192, 260, 8704, 16384, 16384};
        q36_vk_kernel *k = &nx_q8_down[n - 1];
        if (!k->path) *k = Q36_VK_KERNEL("vulkan/nx_q8_down.spv", 3, 20, 4), k->tokens = n, k->wave = 64;
        const q36_gpu_tensor x = {.owner = h->packed, .offset = (uint64_t)first * 65536, .bytes = h->packed->bytes - (uint64_t)first * 65536};
        const q36_gpu_tensor y = {.owner = h->low, .offset = (uint64_t)first * 65536, .bytes = h->low->bytes - (uint64_t)first * 65536};
        const q36_gpu_tensor *b[3] = {down, &x, &y};
        ok = q36_vk_run_unlocked("nx_hc_down", k, b, p, sizeof p, 260, 1, 1);
    }
    ok = ok && q36_vk_run_unlocked("nx_hc_out", &nx_hc_out, mix, &inject, 4, 128, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* NX_Q6=1, the default: Q6_K matrices of width 2048 for 1 to 8 rows of 65536 bytes with
 * nx_q6.comp, whose waves have one block of 256 columns each; 2: two blocks.
 * It adds whole numbers inside a block, where the kernels it replaces round, so
 * sums differ in the last bits. A row has the same bits in any batch. */
static uint32_t nx_q6_step(uint32_t type, uint32_t width, uint32_t tokens) {
    const char *on = getenv("NX_Q6");
    const int step = on ? atoi(on) : 1;
    return (step == 1 || step == 2) && type == 14 && width == 2048 && tokens && tokens <= 8 && q36_vk.ink_tiled && q36_vk.subgroup_size == 64 ? (uint32_t)step : 0;
}

/* Quantizes rows for such a matrix. The blocks that every other kernel reads
 * are there too. Gives 0 if no such matrix follows. */
int q36_gpu_nx_q6_input(q36_gpu_tensor *out, const q36_gpu_tensor *x, uint32_t type, uint32_t width, uint32_t tokens) {
    if (!nx_q6_step(type, width, tokens)) return 0;
    const uint64_t last = (uint64_t)(tokens - 1) * 65536;
    if (!q36_gpu_tensor_range_ok(x, last, 8192) || !q36_gpu_tensor_range_ok(out, last, (1024 + 8 * 144) * 4)) return 0;
    const uint32_t push[3] = {2048, 8, tokens};
    const q36_gpu_tensor *b[3] = {x, out, x};
    pthread_mutex_lock(&q36_vk_mu);
    if (!nx_q6_quant.path) nx_q6_quant = Q36_VK_KERNEL("vulkan/nx_quant.spv", 3, 12, 2), nx_q6_quant.tokens = 2 + 256 * 14, nx_q6_quant.wave = 64;
    const int ok = q36_vk_run_unlocked("nx_quant", &nx_q6_quant, b, push, sizeof push, 8, tokens, 1);
    if (ok) nx_q6_in = nx_input_now(x, out, width, tokens);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Gives 0 if the matrix is not one for this kernel. More than 8 rows of a
 * checked block take it in pieces, so that they agree with generated ones. */
static int nx_q6_matmul(q36_gpu_tensor *out, const q36_gpu_tensor *x, q36_gpu_tensor *weights, uint64_t offset, uint32_t type, uint32_t width,
                        uint32_t rows, uint32_t tokens, uint32_t out_stride, const q36_gpu_tensor *prepared, bool verify) {
    if (verify && tokens > 8 && nx_q6_step(type, width, 8)) {
        for (uint32_t first = 0; first < tokens; first += 8) {
            const uint32_t n = tokens - first < 8 ? tokens - first : 8;
            const uint64_t from = (uint64_t)first * out_stride, at = (uint64_t)first * 65536;
            if (!q36_gpu_tensor_range_ok(out, from, (uint64_t)(n - 1) * out_stride + (uint64_t)rows * 4) ||
                !q36_gpu_tensor_range_ok(x, at, (uint64_t)(n - 1) * 65536 + 8192)) return 0;
            q36_gpu_tensor y = {.owner = out, .offset = from, .bytes = (uint64_t)(n - 1) * out_stride + (uint64_t)rows * 4};
            const q36_gpu_tensor in = {.owner = (q36_gpu_tensor *)x, .offset = at, .bytes = (uint64_t)(n - 1) * 65536 + 8192};
            if (!nx_q6_matmul(&y, &in, weights, offset, type, width, rows, n, out_stride, NULL, true)) return 0;
        }
        return 1;
    }
    const uint32_t step = nx_q6_step(type, width, tokens);
    if (!step || !weights || !weights->interleaved_rows || !rows || rows % 64 || rows / 64 > 65535 || out_stride % 4) return 0;
    const uint64_t bytes = (uint64_t)rows * 1680;
    if (bytes > q36_vk.props.limits.maxStorageBufferRange || !q36_gpu_tensor_range_ok(weights, offset, bytes) ||
        !q36_gpu_tensor_range_ok(out, (uint64_t)(tokens - 1) * out_stride, (uint64_t)rows * 4)) return 0;
    const struct nx_input now = prepared ? nx_input_now(x, prepared, width, tokens) : (struct nx_input){0};
    if (!nx_input_same(&nx_q6_in, &now)) {
        if (!q36_vk.flash_batch_input) q36_vk.flash_batch_input = q36_gpu_tensor_alloc_uninitialized(2304u << 10);
        prepared = q36_vk.flash_batch_input;
        if (!prepared || !q36_gpu_nx_q6_input(q36_vk.flash_batch_input, x, type, width, tokens)) return 0;
    }
    const q36_gpu_tensor w = {.owner = weights, .offset = offset, .bytes = bytes};
    const q36_gpu_tensor *b[3] = {&w, prepared, out};
    const uint32_t push[3] = {16384, 1024, out_stride / 4};
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *k = &nx_q6[step - 1][tokens - 1];
    if (!k->path) *k = Q36_VK_KERNEL(step == 1 ? "vulkan/nx_q6_1.spv" : "vulkan/nx_q6_2.spv", 3, 12, 4), k->tokens = tokens, k->wave = 64;
    const int ok = q36_vk_run_unlocked("nx_q6", k, b, push, sizeof push, rows / 64, 1, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Buffers of their own for the shared expert and the packed inputs, rows of
 * 65536 bytes. The graph keeps several of its buffers in one row, and what
 * writes one of them would wait for what reads another. */
bool q36_gpu_nx_sides(q36_gpu_tensor *side[NX_SIDES], uint32_t tokens) {
    if (!tokens || tokens > 8) return false;
    if (tokens > nx_side_rows) {
        const uint32_t rows = tokens > 2 ? 8 : 2;
        q36_gpu_tensor *fresh[NX_SIDES];
        for (unsigned i = 0; i < NX_SIDES; i++) if (!(fresh[i] = q36_gpu_tensor_alloc_uninitialized((uint64_t)rows * 65536))) {
            while (i--) q36_gpu_tensor_free(fresh[i]);
            return false;
        }
        for (unsigned i = 0; i < NX_SIDES; i++) {
            q36_gpu_tensor_free(nx_side[i]);
            nx_side[i] = fresh[i];
        }
        nx_side_rows = rows;
    }
    memcpy(side, nx_side, sizeof nx_side);
    return true;
}

/* Quantizes the input of a Q8_0 matrix ahead of it, exactly as the product of
 * one row or of up to eight does, which then finds it done. */
int q36_gpu_nx_q8_input(const q36_gpu_tensor *x, uint32_t width, uint32_t tokens) {
    if (!q36_gpu_nx_once() || !tokens || tokens > 8 || q36_vk_qwen4_q8_shape(8, width) < 0) return 1; /* left to the product */
    q36_gpu_tensor **out = tokens > 1 ? &q36_vk.flash_batch_input : &q36_vk.stream_input;
    if (!*out && !(*out = q36_gpu_tensor_alloc_uninitialized(tokens > 1 ? 2304u << 10 : 131072))) return 0;
    if (nx_q8_have(x, *out, 8u << 16 | width, tokens)) return 1;
    const uint32_t p[8] = {20, width, 0, 0, tokens > 1 ? 3u : 0u, tokens > 1 ? width / 32 * 9 : 0, 8, 2};
    q36_gpu_tensor *t[6] = {*out, (q36_gpu_tensor *)x};
    if (!q36_gpu_qwen4_op_rows(t, p, (width + 255) / 256, tokens, true)) return 0;
    nx_q8_note(x, *out, 8u << 16 | width, tokens);
    return 1;
}

/* q36_gpu_qwen4_shared_q8 in two parts: its input, and gate and up. */
enum { NX_SHARED_STRIDE = 64 * 34, NX_SHARED_BYTES = 512 * NX_SHARED_STRIDE };
bool q36_gpu_nx_shared_ready(const void *map, uint64_t size, uint64_t gate, uint64_t up) {
    return q36_vk.ink_tiled && q36_vk_qwen4_q8_shape(8, 2048) >= 0 && q36_vk_cached_range(map, size, gate, NX_SHARED_BYTES) &&
           q36_vk_cached_range(map, size, up, NX_SHARED_BYTES);
}
int q36_gpu_nx_shared_input(q36_gpu_tensor *packed, const q36_gpu_tensor *x, uint32_t tokens) {
    const uint32_t p[8] = {20, 2048, 0, 0, tokens > 1 ? 3u : 0u, 64 * 9, 8, 2};
    q36_gpu_tensor *t[6] = {packed, (q36_gpu_tensor *)x};
    return q36_gpu_qwen4_op_rows(t, p, 8, tokens, true);
}
int q36_gpu_nx_shared(q36_gpu_tensor *out, const q36_gpu_tensor *packed, const void *map, uint64_t size, uint64_t gate, uint64_t up, uint32_t tokens) {
    const q36_gpu_tensor *b[4] = {q36_vk_cached_range(map, size, gate, NX_SHARED_BYTES), packed, out,
                                  q36_vk_cached_range(map, size, up, NX_SHARED_BYTES)};
    if (!b[0] || !b[3] || !tokens || !q36_gpu_tensor_range_ok(out, (uint64_t)(tokens - 1) * 65536, 2048) ||
        !q36_gpu_tensor_range_ok(packed, 0, (uint64_t)tokens * 64 * 36)) return 0;
    const uint32_t p[4] = {2048, 512, NX_SHARED_STRIDE, 16384};
    pthread_mutex_lock(&q36_vk_mu);
    const int ok = tokens == 2 ? q36_vk_run_unlocked("qwen4_shared_q8_pair", &q36_vk.qwen4_shared_q8_pair, b, p, 16, 128, 1, 1) :
                   tokens == 8 ? q36_vk_run_unlocked("qwen4_shared_q8", &q36_vk.qwen4_shared_q8[1], b, p, 16, 128, 1, 1) :
                                 q36_vk_run_unlocked("qwen4_shared_q8", &q36_vk.qwen4_shared_q8[0], b, p, 16, 512, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
