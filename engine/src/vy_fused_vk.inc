/* Kernels that do the work of several of Quarkstar's small ones, for
 * q36_vulkan.c, which includes this file. A token has more than a thousand
 * dispatches that each wait for the one before, so fewer of them is the gain.
 * SPDX-License-Identifier: GPL-3.0-or-later */

static q36_vk_kernel vy_hc_in = Q36_VK_KERNEL("vulkan/vy_hc_in.spv", 4, 8, 12), vy_hc_out = Q36_VK_KERNEL("vulkan/vy_hc_out.spv", 5, 4, 20), vy_q8_down[8];

static q36_vk_kernel vy_q6[2][8], vy_q6_quant, vy_q8[5][8];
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

static q36_vk_kernel vy_muse_attn[2][2], vy_muse_fold, vy_muse_store[2];   /* [q4_0 keys][two rows] */
static const struct { uint8_t type, bytes; const char *path; } vy_dense_types[] = {   /* bytes of a block of 256 weights */
    {10, 84, "vulkan/vy_dense_10.spv"}, {11, 110, "vulkan/vy_dense_11.spv"}, {16, 66, "vulkan/vy_dense_16.spv"},
    {17, 74, "vulkan/vy_dense_17.spv"}, {18, 98, "vulkan/vy_dense_18.spv"}, {19, 50, "vulkan/vy_dense_19.spv"},
    {21, 110, "vulkan/vy_dense_21.spv"}, {22, 82, "vulkan/vy_dense_22.spv"}, {29, 56, "vulkan/vy_dense_29.spv"}};
enum { VY_DENSE_TYPES = sizeof vy_dense_types / sizeof *vy_dense_types, VY_DENSE_TOGETHER = 4 };
static q36_vk_kernel vy_dense[VY_DENSE_TYPES][2][2][VY_DENSE_TOGETHER];   /* [type][four sets][input widened before][rows - 1] */
static bool vy_dense_sets = true;   /* only the kernel laboratory tries without */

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
    for (unsigned i = 0; i < 40; i++) q36_vk_kernel_destroy(&vy_q8[i / 8][i % 8]);
    q36_vk_kernel_destroy(&vy_hc_in);
    q36_vk_kernel_destroy(&vy_hc_out);
    for (unsigned i = 0; i < 8; i++) q36_vk_kernel_destroy(&vy_q8_down[i]);
    for (unsigned i = 0; i < 4; i++) q36_vk_kernel_destroy(&vy_muse_attn[i / 2][i % 2]);
    q36_vk_kernel_destroy(&vy_muse_fold);
    for (unsigned i = 0; i < 2; i++) q36_vk_kernel_destroy(&vy_muse_store[i]);
    for (unsigned i = 0; i < VY_DENSE_TYPES * 4 * VY_DENSE_TOGETHER; i++) q36_vk_kernel_destroy(&vy_dense[0][0][0][i]);
}

/* Q2_K, Q3_K, IQ1_S, IQ1_M: no slower than before for 1, 2, 3, 4 and 8 rows on the PS5, except where a matrix has only
 * 256 rows. The types with a grid of 8 weights need 1.4 to 1.8 times as long for one row. */
static bool vy_dense_gains(uint32_t type) { return type == 10 || type == 11 || type == 19 || type == 29; }

/* VEYRA_MUSE_MM=1: matrices of the types above with vy_dense.comp, for the rows of a generated or a checked step. A
 * row has the same bits in any number of them. Off by default. The input is made 16 bits wide in the kernel for one
 * row, and before it for more; 2 does the first always, 3 the second. Neither changes a bit.
 * 4 is for the PS5 as measured: like 2, but only for the types that are faster than today's kernels for any number of
 * rows. 5 also takes the others for three rows and more, where most of them are faster: these rows then have other last
 * bits than one by itself.
 * Gives 0 if it is switched off or does not know the matrix, and for a few rows of a prompt: these must have the bits
 * they would have in a longer piece of it. */
int q36_gpu_vy_dense(q36_gpu_tensor *out, const void *map, uint64_t size, uint64_t offset, uint32_t type, uint32_t width, uint32_t rows,
                     const q36_gpu_tensor *q8, uint32_t n) {
    const char *on = getenv("VEYRA_MUSE_MM");
    const int set = on ? atoi(on) : 0;
    unsigned t = 0;
    while (t < VY_DENSE_TYPES && vy_dense_types[t].type != type) t++;
    if (set < 1 || set > 5 || t == VY_DENSE_TYPES || (set > 3 && !vy_dense_gains(type) && (set == 4 || n < 3 || type == 21)) || !n || (n > 1 && !q36_vk_micro_batch) || !width || width % 256 || !rows || rows % 16 ||
        rows / 16 > q36_vk.props.limits.maxComputeWorkGroupCount[0]) return 0;
    if (q36_vk.subgroup_size != 64 || !q36_vk.subgroup_arithmetic || !q36_vk.have_storage16 || !q36_vk.have_int16 || !q36_vk.have_f16) return 0;
    const uint32_t blocks = width / 256, row_bytes = blocks * vy_dense_types[t].bytes;
    const uint64_t bytes = (uint64_t)rows * row_bytes;
    if (bytes > q36_vk.props.limits.maxStorageBufferRange || !q36_gpu_tensor_range_ok(out, 0, (uint64_t)n * rows * 4) ||
        !q36_gpu_tensor_range_ok(q8, 0, (uint64_t)n * blocks * sizeof(q36_vk_block_q8_K))) return 0;
    const unsigned char *source = q36_gpu_weight_bytes(map, size, offset, bytes);
    if (!source) return 0;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *tables = q36_vk_iq_tables_unlocked(), *weights = tables ? q36_vk_weight_get_unlocked(source, bytes) : NULL;
    const bool before = set == 3 || (set == 1 && n > 1);
    /* A wave has 8 blocks at a time. With 26 in a row it would be a quarter full in the last round of four, so it
     * takes four sets of rows and does what is left of them at once. This changes the order of the sum, so it goes
     * by the matrix alone. */
    const bool sets = vy_dense_sets && blocks >= 8 && blocks <= 32 && (blocks % 8 == 0 || blocks % 8 == 2) && rows % 64 == 0;
    const q36_gpu_tensor *x = before && weights ? q36_vk_predequant_b16_unlocked(q8, n, blocks, Q36_PANEL_WIDE) : q8;
    int ok = weights && x;
    for (uint32_t first = 0; ok && first < n; first += VY_DENSE_TOGETHER) {
        const uint32_t some = n - first < VY_DENSE_TOGETHER ? n - first : VY_DENSE_TOGETHER, push[4] = {rows, blocks, row_bytes, first};
        q36_vk_kernel *k = &vy_dense[t][sets][before][some - 1];
        if (!k->path) *k = Q36_VK_KERNEL(vy_dense_types[t].path, 5, 16, 1u << 2), k->tokens = some + (before ? 0 : 16) + (sets ? 32 : 0), k->wave = 64;
        /* Each part has its own rows of the output, so the second need not wait for the first. */
        const uint64_t row = (uint64_t)rows * 4;
        const q36_gpu_tensor y = {.owner = out, .offset = first * row, .bytes = some * row}, *b[5] = {weights, q8, &y, tables, x};
        ok = q36_vk_run_unlocked(q36_vk_prof_matmul_shape(type, n, width, rows, "vy_dense", 0), k, b, push, sizeof push, rows / (sets ? 64 : 16), 1, 1);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* VEYRA_MUSE_ATTN=1: attention of Muse with vy_muse_attn.comp, for q8_0 or q4_0 keys and q4_0
 * values. Off by default. The caches of all layers then have aligned rows. */
bool q36_gpu_vy_muse_attn(void) {
    return q36_vk.subgroup_size == 64 && q36_vk.subgroup_shuffle && q36_vk.subgroup_arithmetic && q36_vk.have_f16 && q36_vk.have_int16 && vy_setting("VEYRA_MUSE_ATTN", false);
}

enum { VY_MUSE_HEADS = 32, VY_MUSE_WINDOW = 2048, VY_MUSE_SUMS = VY_MUSE_HEADS * 130 * 4, VY_MUSE_TOGETHER = 8, VY_MUSE_SPANS = 144 };
static uint32_t vy_muse_most = VY_MUSE_SPANS;   /* only the kernel laboratory tries others */

/* The partial sums it needs at least: the spans of eight rows. */
uint64_t q36_gpu_vy_muse_partials(void) { return (uint64_t)VY_MUSE_TOGETHER * VY_MUSE_SPANS * VY_MUSE_SUMS; }

/* Keys of a span for a row that sees the text up to end. A span is a wave for each key head,
 * and 144 spans are four waves on each of the 72 SIMDs. More would only wait for a place. */
static uint32_t vy_muse_span(uint32_t end, uint32_t ring) {
    return ring ? 64 : 64 * ((end + 64 * vy_muse_most - 1) / (64 * vy_muse_most));
}

static uint32_t vy_muse_spans(uint32_t pos, uint32_t n, uint32_t ring, uint32_t span, uint32_t *origin) {
    const uint32_t low = ring && pos + 1 > VY_MUSE_WINDOW ? pos + 1 - VY_MUSE_WINDOW : 0;
    *origin = low / span * span;
    return (pos + n - *origin + span - 1) / span;
}

/* Rows that share a span size, from pos on. The tensors begin at the first of them. */
static int vy_muse_rows(q36_gpu_tensor *out, q36_gpu_tensor *partials, const q36_gpu_tensor *q, const q36_gpu_tensor *k, const q36_gpu_tensor *v,
                        const q36_gpu_tensor *gate, bool q4, uint32_t pos, uint32_t n, uint32_t ring, uint32_t span) {
    uint32_t origin;
    const uint32_t spans = vy_muse_spans(pos, n, ring, span, &origin), last = n - 1;
    const uint64_t bytes = (uint64_t)spans * VY_MUSE_SUMS;
    if (spans > 256 || !q36_gpu_tensor_range_ok(partials, 0, n * bytes)) return 0;
    int ok = 1;
    if (n > 1) {
        const uint32_t push[5] = {pos, ring, origin, spans, span};
        const q36_gpu_tensor y = {.owner = partials, .bytes = (n & ~1u) * bytes}, *b[4] = {&y, q, k, v};
        ok = q36_vk_run_unlocked("vy_muse_attn", &vy_muse_attn[q4][1], b, push, sizeof push, 2, n / 2, spans);
    }
    if (ok && n % 2) {   /* its own part of the tensors, so the two dispatches need no barrier */
        const uint32_t push[5] = {pos + last, ring, origin, spans, span};
        const q36_gpu_tensor y = {.owner = partials, .offset = last * bytes, .bytes = bytes}, x = {.owner = (q36_gpu_tensor *)q, .offset = last * 16384u, .bytes = 16384};
        const q36_gpu_tensor *b[4] = {&y, &x, k, v};
        ok = q36_vk_run_unlocked("vy_muse_attn", &vy_muse_attn[q4][0], b, push, sizeof push, 2, 1, spans);
    }
    const uint32_t push[2] = {origin / span, spans};
    const q36_gpu_tensor *b[3] = {out, partials, gate};
    return ok && q36_vk_run_unlocked("vy_muse_fold", &vy_muse_fold, b, push, sizeof push, VY_MUSE_HEADS, n, 1);
}

/* Attention of rows pos to pos+n of a layer, which are in its cache already, and the gate.
 * Up to 16 rows are taken as they would be alone, so that a checked row has the bits of a
 * generated one: the spans of a row depend on its own place only. More rows are a prompt. */
int q36_gpu_vy_muse_attention(q36_gpu_tensor *out, q36_gpu_tensor *partials, const q36_gpu_tensor *q, const q36_gpu_tensor *k, const q36_gpu_tensor *v,
                              const q36_gpu_tensor *gate, uint32_t key_type, uint32_t pos, uint32_t n, uint32_t ring) {
    if (!q36_gpu_vy_muse_attn() || !n || (key_type != 1 && key_type != 2) || (ring && ring < VY_MUSE_WINDOW + n - 1)) return 0;
    const uint64_t bytes = (uint64_t)n * 16384;
    if (!q36_gpu_tensor_range_ok(out, 0, bytes) || !q36_gpu_tensor_range_ok(q, 0, bytes) || !q36_gpu_tensor_range_ok(gate, 0, bytes)) return 0;
    const uint32_t rows = ring && pos + n > ring ? ring : pos + n;
    if (!q36_gpu_tensor_range_ok(k, 0, (uint64_t)rows * (key_type == 1 ? 272 : 144)) || !q36_gpu_tensor_range_ok(v, 0, (uint64_t)rows * 144)) return 0;
    const uint64_t room = q36_gpu_tensor_bytes(partials) / VY_MUSE_SUMS;
    if (room < n) return 0;
    int ok = 1;
    pthread_mutex_lock(&q36_vk_mu);
    if (!vy_muse_fold.path) {
        static const char *const paths[4] = {"vulkan/vy_muse_attn.spv", "vulkan/vy_muse_attn_2.spv", "vulkan/vy_muse_attn_q4.spv", "vulkan/vy_muse_attn_q4_2.spv"};
        for (unsigned i = 0; i < 4; i++) vy_muse_attn[i / 2][i % 2] = Q36_VK_KERNEL(paths[i], 4, 20, 1), vy_muse_attn[i / 2][i % 2].wave = 64;
        vy_muse_fold = Q36_VK_KERNEL("vulkan/vy_muse_fold.spv", 3, 8, 1), vy_muse_fold.wave = 64;
    }
    if (n > 2 * VY_MUSE_TOGETHER) {
        uint32_t span = 512, origin;
        while (vy_muse_spans(pos, n, ring, span, &origin) * (uint64_t)n > room) span += 64;
        ok = vy_muse_rows(out, partials, q, k, v, gate, key_type == 2, pos, n, ring, span);
    } else for (uint32_t first = 0; ok && first < n;) {
        const uint32_t span = vy_muse_span(pos + first + 1, ring);
        uint32_t count = 1;
        while (first + count < n && count < VY_MUSE_TOGETHER && vy_muse_span(pos + first + count + 1, ring) == span) count++;
        const uint64_t at = (uint64_t)first * 16384, size = (uint64_t)count * 16384;
        q36_gpu_tensor y = {.owner = out, .offset = at, .bytes = size};
        const q36_gpu_tensor x = {.owner = (q36_gpu_tensor *)q, .offset = at, .bytes = size}, g = {.owner = (q36_gpu_tensor *)gate, .offset = at, .bytes = size};
        ok = vy_muse_rows(&y, partials, &x, k, v, &g, key_type == 2, pos + first, count, ring, span);
        first += count;
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* VEYRA_MUSE_STORE=1, with VEYRA_MUSE_ATTN=1: n rows of 256 keys and values into a cache with aligned rows, from place
 * row on, with vy_muse_store.comp. It adds in 32 bits, so now and then a scale is the next 16-bit float. Off by
 * default. Gives 0 if it is switched off or does not know the types. */
int q36_gpu_vy_muse_store(q36_gpu_tensor *kc, q36_gpu_tensor *vc, const q36_gpu_tensor *k, const q36_gpu_tensor *v, uint32_t key_type, uint32_t row, uint32_t n) {
    if (!n || n > q36_vk.props.limits.maxComputeWorkGroupCount[1] || (key_type != 1 && key_type != 2) || !q36_gpu_vy_muse_attn() || !vy_setting("VEYRA_MUSE_STORE", false)) return 0;
    const uint64_t end = (uint64_t)row + n, bytes = (uint64_t)n * 1024, key = key_type == 1 ? 272 : 144;
    if (!q36_gpu_tensor_range_ok(kc, 0, end * key) || !q36_gpu_tensor_range_ok(vc, 0, end * 144) || !q36_gpu_tensor_range_ok(k, 0, bytes) || !q36_gpu_tensor_range_ok(v, 0, bytes)) return 0;
    const q36_gpu_tensor *b[4] = {kc, vc, k, v};
    pthread_mutex_lock(&q36_vk_mu);
    q36_vk_kernel *s = &vy_muse_store[key_type - 1];
    if (!s->path) *s = Q36_VK_KERNEL("vulkan/vy_muse_store.spv", 4, 4, 3), s->tokens = key_type == 1 ? 8 : 4, s->wave = 64;
    const int ok = q36_vk_run_unlocked("vy_muse_store", s, b, &row, sizeof row, 8, n, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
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
 * vy_q6.comp. Its waves have one block of 256 columns each, or two and 32 lanes for
 * 3 and 4 rows, which was faster there. VEYRA_Q6=2: always two, 3: always one.
 * It adds whole numbers inside a block, where the kernels it replaces round, so
 * sums differ in the last bits. A row has the same bits in any batch and form. */
static uint32_t vy_q6_step(uint32_t type, uint32_t width, uint32_t tokens) {
    const char *on = getenv("VEYRA_Q6");
    const int set = on ? atoi(on) : 1;
    if (set < 1 || set > 3 || type != 14 || width != 2048 || !tokens || tokens > 8 || !q36_vk.ink_tiled || q36_vk.subgroup_size != 64) return 0;
    return set == 2 || (set == 1 && (tokens == 3 || tokens == 4)) ? 2 : 1;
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
    if (!k->path) *k = Q36_VK_KERNEL(step == 1 ? "vulkan/vy_q6_1.spv" : "vulkan/vy_q6_2.spv", 3, 12, 4), k->tokens = tokens, k->wave = step == 2 && (tokens == 3 || tokens == 4) ? 32 : 64;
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
static int vy_q8_input(const q36_gpu_tensor *x, uint32_t width, uint32_t tokens) {
    q36_gpu_tensor **out = tokens > 1 ? &q36_vk.flash_batch_input : &q36_vk.stream_input;
    if (!*out && !(*out = q36_gpu_tensor_alloc_uninitialized(tokens > 1 ? 2304u << 10 : 131072))) return 0;
    if (vy_q8_have(x, *out, 8u << 16 | width, tokens)) return 1;
    const uint32_t p[8] = {20, width, 0, 0, tokens > 1 ? 3u : 0u, tokens > 1 ? width / 32 * 9 : 0, 8, 2};
    q36_gpu_tensor *t[6] = {*out, (q36_gpu_tensor *)x};
    if (!q36_gpu_qwen4_op_rows(t, p, (width + 255) / 256, tokens, true)) return 0;
    vy_q8_note(x, *out, 8u << 16 | width, tokens);
    return 1;
}
int q36_gpu_vy_q8_input(const q36_gpu_tensor *x, uint32_t width, uint32_t tokens) {
    if (!q36_gpu_vy_once() || !tokens || tokens > 8 || q36_vk_qwen4_q8_shape(8, width) < 0) return 1; /* left to the product */
    return vy_q8_input(x, width, tokens);
}

/* VEYRA_Q8=1: the Q8_0 matrices of a layer for 1 to 8 rows of 65536 bytes with
 * vy_q8.comp, one row of the matrix for each wave; 2: two rows where the matrix is
 * large. It adds whole numbers inside a block, where the kernels it replaces round,
 * so sums differ in the last bits. A row has the same bits in any batch. */
enum { VY_Q8_64, VY_Q8_64_2, VY_Q8_128, VY_Q8_PACKED, VY_Q8_GLU };
static int vy_q8_on(void) {
    const char *on = getenv("VEYRA_Q8");
    const int set = on ? atoi(on) : 1;
    return (set == 1 || set == 2) && q36_vk.ink_tiled && q36_vk.subgroup_size == 64 && q36_vk_qwen4_q8_shape(8, 2048) >= 0 ? set : 0;
}
static int vy_q8_run_unlocked(unsigned kind, const q36_gpu_tensor *const *b, uint32_t blocks, uint32_t groups, uint32_t tokens, uint32_t out_stride) {
    static const char *const paths[] = {"vulkan/vy_q8_64.spv", "vulkan/vy_q8_64_2.spv", "vulkan/vy_q8_128.spv", "vulkan/vy_q8_packed.spv", "vulkan/vy_q8_glu.spv"};
    const uint32_t push[2] = {blocks * 9, out_stride / 4};
    q36_vk_kernel *k = &vy_q8[kind][tokens - 1];
    if (!k->path) *k = Q36_VK_KERNEL(paths[kind], kind == VY_Q8_GLU ? 4 : 3, 8, 4), k->tokens = tokens, k->wave = 64;
    return q36_vk_run_unlocked(kind == VY_Q8_GLU ? "vy_q8_glu" : "vy_q8", k, b, push, sizeof push, groups, 1, 1);
}

/* Gate and up of the shared expert: {gate, packed inputs, out, up}. Blocks of
 * more than 8 rows, which nobody drafts yet, take it in pieces up to 16. */
static int vy_q8_glu_unlocked(const q36_gpu_tensor *const b[4], uint32_t tokens) {
    if (!vy_q8_on() || !tokens || tokens > 16) return 0;
    int ok = 1;
    for (uint32_t first = 0; ok && first < tokens; first += 8) {
        const uint32_t n = tokens - first < 8 ? tokens - first : 8;
        const q36_gpu_tensor x = {.owner = (q36_gpu_tensor *)b[1], .offset = (uint64_t)first * 64 * 36, .bytes = (uint64_t)n * 64 * 36};
        const q36_gpu_tensor y = {.owner = (q36_gpu_tensor *)b[2], .offset = (uint64_t)first * 65536, .bytes = (uint64_t)(n - 1) * 65536 + 2048};
        const q36_gpu_tensor *part[4] = {b[0], &x, &y, b[3]};
        ok = vy_q8_run_unlocked(VY_Q8_GLU, part, 64, 512, n, 65536);
    }
    return ok;
}

/* Gives 0 if the matrix is not one for this kernel. More than 8 rows of a
 * checked block take it in pieces, so that they agree with generated ones. */
static int vy_q8_matmul(q36_gpu_tensor *out, const q36_gpu_tensor *x, q36_gpu_tensor *weights, uint64_t offset, uint32_t width, uint32_t rows,
                        uint32_t tokens, uint32_t out_stride, bool verify) {
    const int on = vy_q8_on();
    if (!on || !tokens || (tokens > 8 && !verify) || !weights || !rows || out_stride % 4) return 0;
    unsigned kind;
    if (weights->qwen4_q8_packed) {
        if (width != 512 || rows % 8) return 0;
        kind = VY_Q8_PACKED;
    } else if (width == 4096) kind = VY_Q8_128;
    else if (width == 2048) kind = on == 2 && rows >= 2048 && rows % 2 == 0 ? VY_Q8_64_2 : VY_Q8_64;
    else return 0;
    const uint32_t blocks = width / 32, groups = kind == VY_Q8_PACKED ? rows / 8 : kind == VY_Q8_64_2 ? rows / 2 : rows;
    const uint64_t bytes = (uint64_t)rows * blocks * 34;
    if (groups > 65535 || bytes > q36_vk.props.limits.maxStorageBufferRange || !q36_gpu_tensor_range_ok(weights, offset, bytes) ||
        !q36_gpu_tensor_range_ok(x, (uint64_t)(tokens - 1) * 65536, (uint64_t)width * 4) ||
        !q36_gpu_tensor_range_ok(out, (uint64_t)(tokens - 1) * out_stride, (uint64_t)rows * 4)) return 0;
    const q36_gpu_tensor w = {.owner = weights, .offset = offset, .bytes = bytes};
    int ok = 1;
    for (uint32_t first = 0; ok && first < tokens; first += 8) {
        const uint32_t n = tokens - first < 8 ? tokens - first : 8;
        const q36_gpu_tensor in = {.owner = (q36_gpu_tensor *)x, .offset = (uint64_t)first * 65536, .bytes = (uint64_t)(n - 1) * 65536 + width * 4};
        const q36_gpu_tensor y = {.owner = out, .offset = (uint64_t)first * out_stride, .bytes = (uint64_t)(n - 1) * out_stride + rows * 4};
        if (!vy_q8_input(&in, width, n)) return 0;
        const q36_gpu_tensor *b[3] = {&w, n > 1 ? q36_vk.flash_batch_input : q36_vk.stream_input, &y};
        pthread_mutex_lock(&q36_vk_mu);
        ok = vy_q8_run_unlocked(kind, b, blocks, groups, n, out_stride);
        pthread_mutex_unlock(&q36_vk_mu);
    }
    return ok;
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
    const int ok = vy_q8_on() ? vy_q8_glu_unlocked(b, tokens) : tokens == 2 ? q36_vk_run_unlocked("qwen4_shared_q8_pair", &q36_vk.qwen4_shared_q8_pair, b, p, 16, 128, 1, 1) :
                   tokens == 8 ? q36_vk_run_unlocked("qwen4_shared_q8", &q36_vk.qwen4_shared_q8[1], b, p, 16, 128, 1, 1) :
                                 q36_vk_run_unlocked("qwen4_shared_q8", &q36_vk.qwen4_shared_q8[0], b, p, 16, 512, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
