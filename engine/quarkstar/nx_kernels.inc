/* The kernel laboratory, for q36_vulkan.c, which includes it: runs kernels alone
 * on made-up tensors of the real sizes, times them on the GPU and compares every
 * result with the same sum done here. Nothing is read from a model.
 *
 * A line for each: the middle and the shortest time between two barriers, the
 * time per run when eight follow each other without one, the weights read, and
 * how many of the results have exactly the bits of the reference.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { NXK_RUNS = 64, NXK_BUFFERS = 8 };

static struct {
    uint32_t runs, seed;
    const char *only;
    uint64_t pool;
    bool failed;
} nxk;

static uint32_t nxk_random(void) {
    nxk.seed ^= nxk.seed << 13, nxk.seed ^= nxk.seed >> 17, nxk.seed ^= nxk.seed << 5;
    return nxk.seed;
}

static int nxk_by_value(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

struct nxk_time { double middle, least, flow; bool ok; };

/* A run of a kernel: its tensors and its groups. */
struct nxk_run { q36_vk_kernel *kernel; const q36_gpu_tensor *b[NXK_BUFFERS]; const void *push; uint32_t bytes, groups[3]; };

/* Records runs, waits, and gives when each began and ended, in nanoseconds. */
static bool nxk_record(const struct nxk_run *run, uint32_t count, bool apart, double (*at)[2]) {
    bool ok = q36_vk_flush_unlocked() && q36_vk.prof_kernel && 2 * count <= Q36_VK_PROF_QUERY_CAP;
    for (uint32_t i = 0; ok && i < count; i++) {
        if (apart) q36_vk_hazard_all = true;
        ok = q36_vk_run_unlocked("nxk", run[i].kernel, run[i].b, run[i].push, run[i].bytes, run[i].groups[0], run[i].groups[1], run[i].groups[2]);
    }
    ok = q36_vk_flush_unlocked() && ok;
    static uint64_t ticks[2 * NXK_RUNS][2];
    if (!ok || vkGetQueryPoolResults(q36_vk.device, q36_vk.query_pool, 0, 2 * count, sizeof ticks[0] * 2 * count, ticks, sizeof ticks[0],
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS) return false;
    for (uint32_t i = 0; i < 2 * count; i++) {
        if (!ticks[i][1]) return false;
        at[i / 2][i % 2] = (double)(ticks[i][0] - ticks[0][0]) * q36_vk.props.limits.timestampPeriod;
    }
    return true;
}

static struct nxk_time nxk_time(const struct nxk_run *run, uint32_t count) {
    static double at[NXK_RUNS][2], took[NXK_RUNS];
    struct nxk_time t = {.ok = true};
    if (count == 1) { /* only the results matter */
        t.ok = nxk_record(run, 1, true, at);
        t.middle = t.least = t.flow = at[0][1] * 1e-3;
        return t;
    }
    nxk_record(run, 2, true, at); /* pipelines, and memory touched for the first time */
    if (!nxk_record(run, count, true, at)) return (struct nxk_time){0};
    for (uint32_t i = 0; i < count; i++) took[i] = (at[i][1] - at[i][0]) * 1e-3;
    qsort(took, count, sizeof *took, nxk_by_value);
    t.middle = took[count / 2], t.least = took[0];
    double flow[NXK_RUNS / 8 + 1];
    uint32_t n = 0;
    for (uint32_t i = 0; i + 8 <= count; i += 8, n++) {
        /* Eight runs, each with tensors of its own to write. */
        if (!nxk_record(run + i, 8, false, at)) return (struct nxk_time){0};
        double last = 0;
        for (uint32_t j = 0; j < 8; j++) if (at[j][1] > last) last = at[j][1];
        flow[n] = last * 1e-3 / 8;
    }
    qsort(flow, n, sizeof *flow, nxk_by_value);
    t.flow = n ? flow[n / 2] : 0;
    return t;
}

struct nxk_match { uint32_t same, of; double worst; };
static struct nxk_match nxk_compare(const float *got, const float *want, uint32_t n) {
    struct nxk_match m = {.of = n};
    double scale = 0;
    for (uint32_t i = 0; i < n; i++) scale += (double)want[i] * want[i];
    scale = sqrt(scale / n);
    for (uint32_t i = 0; i < n; i++) {
        if (!memcmp(&got[i], &want[i], 4)) m.same++;
        const double off = fabs((double)got[i] - want[i]) / scale;
        if (!(off <= m.worst)) m.worst = off;
    }
    return m;
}

static q36_gpu_tensor nxk_view(q36_gpu_tensor *t, uint64_t offset, uint64_t bytes) {
    return (q36_gpu_tensor){.owner = t, .offset = offset, .bytes = bytes};
}

/* ----------------------------------------------------------------- experts */

/* The weights of row r of eight in a packed block, times their group's factor. */
static void nxk_row(uint32_t type, const uint32_t *q, unsigned r, int w[256], float *d, int least[8], float *dmin) {
    const uint32_t bytes = nx_expert_block(type);
    const uint16_t *half = (const uint16_t *)(q + 2 * bytes - 4);
    memset(least, 0, 8 * sizeof *least);
    *dmin = 0;
    if (type == 18 || type == 21) {
        *d = q36_quant_f16_to_f32(half[r]);
        for (unsigned g = 0; g < 8; g++) for (unsigned c = 0; c < 8; c++) {
            uint32_t entry, sign, factor;
            if (type == 18) {
                entry = q36_iq3xxs_grid[q[(g < 4 ? 0 : 64) + 8 * r + c] >> (8 * (g % 4)) & 255];
                sign = q[128 + 8 * r + 2 * (c / 2) + g / 4] >> (7 * (g % 4)) & 127;
                sign |= (uint32_t)__builtin_parity(sign) << 7;
                sign >>= 4 * (c % 2);
                factor = 2 * (q[128 + 8 * r + g] >> 28) + 1;
            } else {
                const uint32_t *at = q + 27 * g;
                const uint32_t *grid = (const uint32_t *)q36_vk_iq_tables_unlocked()->data + 2592;
                entry = grid[(at[2 * r + c / 4] >> (8 * (c % 4)) & 255) | (at[24 + r / 4] >> (8 * (r % 4)) >> c & 1) << 8];
                sign = at[16 + r] >> (4 * c);
                factor = 2 * (at[26] >> (4 * r) & 15) + 1;
            }
            for (unsigned k = 0; k < 4; k++) {
                const int v = (int)(entry >> (8 * k) & 255) * (int)factor;
                w[32 * g + 4 * c + k] = sign >> k & 1 ? -v : v;
            }
        }
        return;
    }
    static const int map[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    uint8_t b[144];
    for (unsigned j = 0; j < bytes / 4; j++) memcpy(b + 4 * j, q + 8 * j + r, 4);
    uint16_t h[2];
    memcpy(h, b, 4);
    *d = q36_quant_f16_to_f32(h[0]);
    for (unsigned g = 0; g < 8; g++) {
        int factor;
        if (type == 23) factor = (int)((b[4 + g / 2] >> (4 * (g % 2)) & 15) | (h[1] >> (2 * g) & 3) << 4) - 32;
        else if (g < 4) factor = b[4 + g] & 63, least[g] = b[8 + g] & 63;
        else factor = (b[12 + g - 4] & 15) | (b[4 + g - 4] >> 6) << 4, least[g] = (b[12 + g - 4] >> 4) | (b[8 + g - 4] >> 6) << 4;
        for (unsigned j = 0; j < 32; j++) {
            if (type == 23) w[32 * g + j] = factor * map[b[8 + 16 * g + j % 16] >> (j < 16 ? 0 : 4) & 15];
            else w[32 * g + j] = factor * (b[16 + 32 * (g / 2) + j] >> (4 * (g % 2)) & 15);
        }
    }
    if (type == 12) *dmin = q36_quant_f16_to_f32(h[1]);
}

/* The activations of 256 columns as nx_expert.comp reads them: halfword pairs
 * in the order of its products, and what the bias of the weights adds. */
static void nx_wide(uint32_t type, const int8_t *x, uint32_t *out) {
    for (unsigned g = 0; g < 8; g++) for (unsigned c = 0; c < 8; c++) {
        const int8_t *v = x + 32 * g + 4 * c;
        for (unsigned k = 0; k < 2; k++) {
            int a = v[k], b = v[k + 2];
            if (type == 23) a = x[32 * g + 2 * c + k], b = x[32 * g + 2 * c + k + 16];
            if (type == 21) a *= 2, b *= 2;
            out[16 * g + 2 * c + k] = (uint32_t)(a & 0xffff) | (uint32_t)b << 16;
        }
    }
    for (unsigned g = 0; g < 8; g++) {
        int half[2][2] = {{0}};
        for (unsigned c = 0; c < 8; c++) for (unsigned k = 0; k < 4; k++) half[c / 4][k / 2] += x[32 * g + 4 * c + k];
        if (type == 18) for (unsigned q = 0; q < 2; q++) out[128 + 2 * g + q] = (uint32_t)(-32 * half[q][0] & 0xffff) | (uint32_t)(-32 * half[q][1]) << 16;
        else if (type == 21) out[128 + g] = (uint32_t)(-15 * (half[0][0] + half[1][0]) & 0xffff) | (uint32_t)(-15 * (half[0][1] + half[1][1])) << 16;
        else out[128 + g] = (uint32_t)(half[0][0] + half[0][1] + half[1][0] + half[1][1]);
        if (type != 18) out[136 + g] = 0;
    }
}

/* One row of an expert times one input: what every kernel must give. The
 * console's build may reorder sums, which would make its own reference wrong. */
static float nxk_product(uint32_t type, const uint32_t *base, uint32_t row, uint32_t blocks, const uint32_t *x) {
#ifdef __clang__
#pragma clang fp contract(off) reassociate(off)
#endif
    const uint32_t block = nx_expert_block(type);
    float sum = 0, less = 0;
    for (unsigned b = 0; b < blocks; b++) {
        int w[256], least[8], acc = 0, mins = 0;
        float d, dmin, xd;
        nxk_row(type, base + (uint64_t)(row / 8 * blocks + b) * 2 * block, row % 8, w, &d, least, &dmin);
        memcpy(&xd, x + 74 * b, 4);
        const int8_t *v = (const int8_t *)(x + 74 * b + 2);
        for (unsigned i = 0; i < 256; i++) acc += w[i] * v[i], mins += least[i / 32] * v[i];
        const float ds = d * xd, ms = dmin * xd;
        sum = fmaf(ds, (float)acc, sum);
        less = fmaf(ms, (float)mins, less);
    }
    const float v = sum - less;
    return v * (type == 18 ? 0.25f : 1);
}

static const char *nxk_type(uint32_t type) {
    return type == 18 ? "IQ3_XXS" : type == 21 ? "IQ3_S" : type == 23 ? "IQ4_XS" : type == 12 ? "Q4_K" : "?";
}

static bool nxk_experts(void) {
    static const uint32_t types[] = {18, 21, 23, 12}, token_counts[] = {1, 2, 8};
    enum { TOKENS = 8 };
    q36_gpu_tensor *weights = q36_vk_tensor_alloc_kind_unlocked(nxk.pool, true, false);
    q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * 65536, true, true);
    q36_gpu_tensor *ids = q36_vk_tensor_alloc_kind_unlocked((uint64_t)TOKENS * 65536 + 65536, true, true);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * 131072, false, true);
    float *want = malloc(TOKENS * 131072);
    if (!weights || !in || !ids || !out || !want) return false;
    weights->weight_only = true;
    uint32_t *fill = (uint32_t *)weights->data;
    bool filled = false;
    for (unsigned t = 0; t < 4; t++) for (unsigned down = 0; down < 2; down++) {
        const uint32_t type = types[t], block = nx_expert_block(type), width = down ? 512 : 2048, rows = down ? 2048 : 512, blocks = width / 256;
        char name[64];
        snprintf(name, sizeof name, "experts/%s/%s", nxk_type(type), down ? "down" : "gate");
        if (nxk.only && !strstr(name, nxk.only)) continue;
        const uint64_t record = (uint64_t)rows * blocks * block, slots = nxk.pool / record;
        if (slots < 16) { printf("FAIL %s needs a larger pool\n", name); return false; }
        if (!filled) for (uint64_t i = 0; i < nxk.pool / 4; i++) fill[i] = nxk_random();
        filled = true;
        /* A block's own scale must be a sane number. Any other bits will do. */
        for (uint64_t b = 0; b < slots * (rows / 8) * blocks; b++) {
            uint32_t *q = fill + b * 2 * block;
            for (unsigned r = 0; r < 8; r++) {
                const uint32_t d = 0x0c00 + nxk_random() % 0x0c00, m = 0x0c00 + nxk_random() % 0x0c00;
                if (type == 23) q[r] = (q[r] & 0xffff0000u) | d;
                else if (type == 12) q[r] = d | m << 16;
                else ((uint16_t *)(q + 2 * block - 4))[r] = (uint16_t)d;
            }
        }
        for (unsigned k = 0; k < TOKENS; k++) {
            uint32_t *x = (uint32_t *)in->data + 16384 * k;
            for (unsigned path = 0; path < (down ? 8 : 1); path++) for (unsigned b = 0; b < blocks; b++) {
                uint32_t *q = x + (path * blocks + b) * 74;
                const float scale = (float)(1 + nxk_random() % 1000) * 1e-4f;
                memcpy(q, &scale, 4);
                int8_t *v = (int8_t *)(q + 1);
                int16_t *sum = (int16_t *)(q + 65);
                memset(sum, 0, 36);
                for (unsigned i = 0; i < 256; i++) v[i] = (int8_t)(nxk_random() % 255 - 127);
                /* As ggml's q8_K: a float, 256 bytes, 16 halfwords, here with a word between. */
                memmove(v + 4, v, 256);
                memset(v, 0, 4);
                v += 4, sum += 2;
                for (unsigned i = 0; i < 256; i++) sum[i / 16] = (int16_t)(sum[i / 16] + v[i]);
                nx_wide(type, v, x + (down ? 2048 : 1024) + (path * blocks + b) * 144);
            }
        }
        uint32_t *slot = (uint32_t *)ids->data;
        for (unsigned i = 0; i < TOKENS * 16384 + 16384; i++) slot[i] = nxk_random() % slots;
        const struct { const char *path; uint32_t key, wave, local; const char *only; } kernels[] = {
            {"vulkan/quant_matvec_nx.spv", (type == 12 || type == 23 ? 3 : 2) * Q36_VK_INK_ALT_WEIGHT + 64 * width + type, 0, 8, NULL},
            {"vulkan/nx_expert_18s.spv", width, 64, 512 / blocks, "IQ3_XXS"}, {"vulkan/nx_expert_18s.spv", width, 32, 512 / blocks, "IQ3_XXS"},
            {"vulkan/nx_expert_21s.spv", width, 64, 512 / blocks, "IQ3_S"}, {"vulkan/nx_expert_21s.spv", width, 32, 512 / blocks, "IQ3_S"},
            {"vulkan/nx_expert_23s.spv", width, 64, 512 / blocks, "IQ4_XS"}, {"vulkan/nx_expert_23s.spv", width, 32, 512 / blocks, "IQ4_XS"},
            {"vulkan/nx_expert_12s.spv", width, 64, 512 / blocks, "Q4_K"}, {"vulkan/nx_expert_12s.spv", width, 32, 512 / blocks, "Q4_K"},
            {"vulkan/nx_expert_18.spv", width, 64, 128, "IQ3_XXS"}, {"vulkan/nx_expert_18.spv", width, 32, 128, "IQ3_XXS"},
            {"vulkan/nx_expert_18w.spv", width, 64, 128, "IQ3_XXS"}, {"vulkan/nx_expert_18w.spv", width, 32, 128, "IQ3_XXS"},
            {"vulkan/nx_expert_21.spv", width, 64, 128, "IQ3_S"}, {"vulkan/nx_expert_21.spv", width, 32, 128, "IQ3_S"},
            {"vulkan/nx_expert_23.spv", width, 64, 128, "IQ4_XS"}, {"vulkan/nx_expert_23.spv", width, 32, 128, "IQ4_XS"},
            {"vulkan/nx_expert_12.spv", width, 64, 128, "Q4_K"}, {"vulkan/nx_expert_12.spv", width, 32, 128, "Q4_K"},
        };
        q36_gpu_tensor *tables = type == 21 ? q36_vk_iq_tables_unlocked() : q36_vk_ink_tables_unlocked();
        if (!tables) return false;
        bool have = false;
        const uint32_t check = (nxk.runs - 1) % 8; /* where the last run writes */
        for (unsigned k = 0; k < sizeof kernels / sizeof *kernels; k++) {
            if ((kernels[k].only || getenv("NXK_NEW")) && strcmp(kernels[k].only ? kernels[k].only : "", nxk_type(type))) continue;
            q36_vk_kernel kernel = Q36_VK_KERNEL(kernels[k].path, 5, 28, 4);
            kernel.tokens = kernels[k].key;
            kernel.wave = kernels[k].wave;
            for (unsigned n = 0; n < 3; n++) {
                const uint32_t tokens = token_counts[n];
                const uint32_t push[7] = {width, rows, blocks * block, down ? 2 : 1, (uint32_t)record, 0, (uint32_t)slots};
                static struct nxk_run runs[NXK_RUNS];
                static q36_gpu_tensor id[NXK_RUNS], to[NXK_RUNS];
                for (uint32_t i = 0; i < nxk.runs; i++) {
                    id[i] = nxk_view(ids, 256 * i, (uint64_t)TOKENS * 65536);
                    to[i] = nxk_view(out, (uint64_t)(i % 8) * TOKENS * 131072, TOKENS * 131072);
                    runs[i] = (struct nxk_run){&kernel, {weights, in, &to[i], tables, &id[i]}, push, sizeof push, {rows / kernels[k].local, 8, tokens}};
                }
                memset(out->data + (uint64_t)check * TOKENS * 131072, 0, TOKENS * 131072);
                const struct nxk_time t = nxk_time(runs, nxk.runs);
                if (!t.ok) { printf("FAIL %s %s\n", name, kernels[k].path); nxk.failed = true; q36_vk_kernel_destroy(&kernel); break; }
                /* The reference, once for all kernels and as many tokens as the last count has. */
                const uint32_t stride = down ? 32768 : 16384;
                for (unsigned k2 = 0; !have && k2 < TOKENS; k2++) for (unsigned path = 0; path < 8; path++) {
                    const uint32_t *base = fill + (uint64_t)slot[64 * (nxk.runs - 1) + 16384 * k2 + path] * record / 4;
                    const uint32_t *x = (uint32_t *)in->data + 16384 * k2 + (down ? path * blocks * 74 : 0);
                    for (unsigned row = 0; row < rows; row++) want[k2 * 32768 + path * rows + row] = nxk_product(type, base, row, blocks, x);
                }
                have = true;
                struct nxk_match m = {0};
                for (unsigned k2 = 0; k2 < tokens; k2++) {
                    const struct nxk_match one = nxk_compare((float *)(out->data + (uint64_t)check * TOKENS * 131072) + k2 * stride, want + k2 * 32768, 8 * rows);
                    m.same += one.same, m.of += one.of;
                    if (!(one.worst <= m.worst)) m.worst = one.worst;
                }
                const double bytes = (double)record * 8 * tokens;
                printf("nxk %s rows=%u %s wave=%u us=%.2f least=%.2f flow=%.2f MB=%.2f GB/s=%.0f same=%u/%u off=%.1e\n", name, tokens,
                       strrchr(kernels[k].path, '/') + 1, kernels[k].wave, t.middle, t.least, t.flow, bytes * 1e-6, bytes / t.flow * 1e-3, m.same, m.of, m.worst);
                if (!(m.worst < 1e-4)) nxk.failed = true;
            }
            q36_vk_kernel_destroy(&kernel);
        }
    }
    free(want);
    q36_vk_tensor_free_unlocked(weights);
    q36_vk_tensor_free_unlocked(in);
    q36_vk_tensor_free_unlocked(ids);
    q36_vk_tensor_free_unlocked(out);
    return true;
}

/* -------------------------------------------------------------- activations */

/* The quantizers in front of the experts: the present ones, and the one that
 * writes the values as pairs too. All must give the same block. */
static bool nxk_quant(void) {
    enum { TOKENS = 2, ROW = 16384 };
    static const struct { const char *name, *path; uint32_t key, wave, buffers, blocks, wide, type; } k[] = {
        {"quant/gate", "vulkan/quantize_q8_k.spv", 0, 0, 2, 8, 0, 0},
        {"quant/gate/IQ3_XXS", "vulkan/nx_quant.spv", 2 + 256 * 18, 64, 3, 8, 1024, 18},
        {"quant/gate/IQ3_S", "vulkan/nx_quant.spv", 2 + 256 * 21, 64, 3, 8, 1024, 21},
        {"quant/gate/IQ4_XS", "vulkan/nx_quant.spv", 2 + 256 * 23, 64, 3, 8, 1024, 23},
        {"quant/gate/Q4_K", "vulkan/nx_quant.spv", 2 + 256 * 12, 64, 3, 8, 1024, 12},
        {"quant/down", "vulkan/qwen4_hc_quant.spv", 1, 0, 3, 16, 0, 0},
        {"quant/down/IQ3_XXS", "vulkan/nx_quant.spv", 1 + 256 * 18, 64, 3, 16, 2048, 18},
        {"quant/down/IQ3_S", "vulkan/nx_quant.spv", 1 + 256 * 21, 64, 3, 16, 2048, 21},
        {"quant/down/IQ4_XS", "vulkan/nx_quant.spv", 1 + 256 * 23, 64, 3, 16, 2048, 23},
        {"quant/down/Q4_K", "vulkan/nx_quant.spv", 1 + 256 * 12, 64, 3, 16, 2048, 12},
    };
    if (nxk.only && !strstr("quant", nxk.only) && strncmp(nxk.only, "quant", 5)) return true;
    q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * ROW * 4, true, true), *up = q36_vk_tensor_alloc_kind_unlocked(TOKENS * ROW * 4, true, true);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * ROW * 4, false, true);
    uint32_t *want = calloc(TOKENS * ROW, 4);
    if (!in || !up || !out || !want) return false;
    /* Sums of uniform numbers, and one block of zeros. */
    for (uint32_t i = 0; i < TOKENS * ROW; i++) {
        float *x = (float *)in->data, *y = (float *)up->data;
        x[i] = y[i] = 0;
        for (int j = 0; j < 4; j++) x[i] += (float)nxk_random() * 0x1p-31f - 1, y[i] += (float)nxk_random() * 0x1p-32f - 0.5f;
        if (i % ROW / 256 == 3) x[i] = 0;
    }
    const uint32_t check = (nxk.runs - 1) % 8;
    for (unsigned i = 0; i < sizeof k / sizeof *k; i++) {
        q36_vk_kernel kernel = Q36_VK_KERNEL(k[i].path, k[i].buffers, 12, 2);
        kernel.tokens = k[i].key, kernel.wave = k[i].wave;
        const uint32_t tokens = k[i].path[7] == 'q' && k[i].blocks == 8 ? 1 : TOKENS; /* the old one has rows without gaps */
        const uint32_t push[3] = {256 * k[i].blocks, k[i].blocks, tokens};
        static struct nxk_run runs[NXK_RUNS];
        static q36_gpu_tensor to[NXK_RUNS];
        for (uint32_t r = 0; r < nxk.runs; r++) {
            to[r] = nxk_view(out, (uint64_t)(r % 8) * TOKENS * ROW * 4, TOKENS * ROW * 4);
            runs[r] = (struct nxk_run){&kernel, {in, &to[r], up}, push, sizeof push, {k[i].blocks, tokens, 1}};
        }
        memset(out->data, 0, out->bytes);
        const struct nxk_time t = nxk_time(runs, nxk.runs);
        const uint32_t *got = (uint32_t *)(out->data + (uint64_t)check * TOKENS * ROW * 4);
        /* The first of each three is the present quantizer, and the reference. */
        if (!k[i].wide) memcpy(want, got, TOKENS * ROW * 4);
        uint32_t same = 0, of = 0, pairs = 0, pairs_of = 0;
        for (uint32_t row = 0; row < tokens; row++) for (uint32_t b = 0; b < k[i].blocks; b++) {
            const uint32_t *g = got + row * ROW + b * 74, *w = want + row * ROW + b * 74;
            /* Of the present gate quantizer there is only one row. */
            if (row == 0 || k[i].blocks != 8) for (unsigned j = 0; j < 74; j++) same += g[j] == w[j], of++;
            if (!k[i].wide) continue;
            uint32_t wide[144];
            nx_wide(k[i].type, (const int8_t *)(g + 2), wide);
            const unsigned words = k[i].type == 18 ? 144 : 136;
            for (unsigned j = 0; j < words; j++) pairs += got[row * ROW + k[i].wide + b * 144 + j] == wide[j], pairs_of++;
        }
        const bool right = t.ok && same == of && pairs == pairs_of;
        printf("nxk %s rows=%u %s wave=%u us=%.2f least=%.2f flow=%.2f same=%u/%u pairs=%u/%u%s\n", k[i].name, tokens, strrchr(k[i].path, '/') + 1,
               k[i].wave, t.middle, t.least, t.flow, same, of, pairs, pairs_of, right ? "" : " FAIL");
        if (!right) nxk.failed = true;
        q36_vk_kernel_destroy(&kernel);
    }
    free(want);
    q36_vk_tensor_free_unlocked(in);
    q36_vk_tensor_free_unlocked(up);
    q36_vk_tensor_free_unlocked(out);
    return true;
}

/* ------------------------------------------------------------------- reads */

/* What a dispatch of a size can reach that does nothing but read, when a wave
 * asks for all its memory at once, and when it does so in 2, 4 or 8 steps. */
static bool nxk_reads(void) {
    if (!nxk.only || strcmp(nxk.only, "read")) return true;
    static const uint32_t kib[] = {128, 512, 1024, 3072, 12288, 49152}, at_once[] = {1, 4, 8}, steps[] = {1, 2, 4, 8};
    q36_gpu_tensor *from = q36_vk_tensor_alloc_kind_unlocked(nxk.pool + 65536, true, false), *out = q36_vk_tensor_alloc_kind_unlocked(8 << 20, false, true);
    if (!from || !out) return false;
    from->weight_only = true;
    for (uint64_t i = 0; i < from->bytes / 4; i++) ((uint32_t *)from->data)[i] = nxk_random();
    for (unsigned a = 0; a < 3; a++) for (unsigned s = 0; s < 4; s++) {
        q36_vk_kernel kernel = Q36_VK_KERNEL("vulkan/nx_read.spv", 2, 8, 1);
        kernel.tokens = at_once[a] + 256 * steps[s];
        for (unsigned z = 0; z < sizeof kib / sizeof *kib; z++) {
            const uint32_t each = 1024 * at_once[a] * steps[s], groups = kib[z] * 1024 / each;
            const uint64_t bytes = (uint64_t)groups * each;
            if (!groups || groups > 65535 || bytes * nxk.runs > 64 * nxk.pool) continue;
            static struct nxk_run runs[NXK_RUNS];
            static q36_gpu_tensor to[NXK_RUNS];
            static uint32_t push[NXK_RUNS][2];
            for (uint32_t r = 0; r < nxk.runs; r++) {
                to[r] = nxk_view(out, (uint64_t)(r % 8) << 20, 1 << 20);
                push[r][0] = (uint32_t)((bytes * r % (nxk.pool - bytes)) / 256 * 16);
                runs[r] = (struct nxk_run){&kernel, {from, &to[r]}, push[r], 8, {groups, 1, 1}};
            }
            const struct nxk_time t = nxk_time(runs, nxk.runs);
            printf("nxk read/%u waves=%u lines=%u steps=%u us=%.2f least=%.2f flow=%.2f GB/s=%.0f flow=%.0f%s\n", kib[z], groups, 8 * at_once[a], steps[s],
                   t.middle, t.least, t.flow, bytes / t.middle * 1e-3, bytes / t.flow * 1e-3, t.ok ? "" : " FAIL");
            if (!t.ok) nxk.failed = true;
        }
        q36_vk_kernel_destroy(&kernel);
    }
    q36_vk_tensor_free_unlocked(from);
    q36_vk_tensor_free_unlocked(out);
    return true;
}

/* kernels [-n RUNS] [-mib POOL] [-only PART]: PART is part of a line's name.
 * One run only compares the results, which is all a PC can do. PART "read"
 * measures plain reads, which nothing else does. */
int q36_gpu_nx_kernels(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    nxk.runs = 32, nxk.seed = 1, nxk.pool = 192ull << 20;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-n")) nxk.runs = (uint32_t)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-mib")) nxk.pool = strtoull(argv[i + 1], NULL, 10) << 20;
        else if (!strcmp(argv[i], "-only")) nxk.only = argv[i + 1];
        else { printf("FAIL unknown option %s\n", argv[i]); return 2; }
    }
    if (nxk.runs != 1 && (nxk.runs < 8 || nxk.runs > NXK_RUNS)) { printf("FAIL 1 run, or 8 to %d\n", NXK_RUNS); return 2; }
    setenv("Q36_VK_PROF_KERNEL", "1", 1);
    if (!q36_gpu_init()) { printf("FAIL no GPU\n"); return 1; }
    pthread_mutex_lock(&q36_vk_mu);
    const bool ok = nxk_reads() && nxk_quant() && nxk_experts();
    pthread_mutex_unlock(&q36_vk_mu);
    printf("kernels: %s\n", ok && !nxk.failed ? "all right" : "FAIL");
    return ok && !nxk.failed ? 0 : 1;
}
