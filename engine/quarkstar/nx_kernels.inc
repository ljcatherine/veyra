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

static uint32_t nxk_block(uint32_t type) { return type == 14 ? 210 : nx_expert_block(type); }

/* The weights of row r of eight in a packed block, times their group's factor. */
static void nxk_row(uint32_t type, const uint32_t *q, unsigned r, int w[256], float *d, int least[8], float *dmin) {
    const uint32_t bytes = nxk_block(type);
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
    if (type == 14) {
        uint8_t b[208];
        for (unsigned j = 0; j < 52; j++) memcpy(b + 4 * j, q + 8 * j + r, 4);
        *d = q36_quant_f16_to_f32(half[r]);
        for (unsigned g = 0; g < 8; g++) for (unsigned j = 0; j < 32; j++) {
            const int low = b[64 * (g / 4) + 32 * (g % 2) + j] >> (4 * (g % 4 / 2)) & 15, high = b[128 + 32 * (g / 4) + j] >> (2 * (g % 4)) & 3;
            w[32 * g + j] = (int8_t)b[192 + 2 * g + j / 16] * ((low | high << 4) - 32);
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
        else if (type == 14) for (unsigned q = 0; q < 2; q++) out[128 + 2 * g + q] = (uint32_t)(-32 * half[q][0] - 1 & 0xffff) | (uint32_t)(-32 * half[q][1] - 1) << 16;
        else if (type == 21) out[128 + g] = (uint32_t)(-15 * (half[0][0] + half[1][0]) & 0xffff) | (uint32_t)(-15 * (half[0][1] + half[1][1])) << 16;
        else out[128 + g] = (uint32_t)(half[0][0] + half[0][1] + half[1][0] + half[1][1]);
        if (type != 18 && type != 14) out[136 + g] = 0;
    }
}

/* One row of an expert times one input: what every kernel must give. The
 * console's build may reorder sums, which would make its own reference wrong. */
static float nxk_product(uint32_t type, const uint32_t *base, uint32_t row, uint32_t blocks, const uint32_t *x) {
#ifdef __clang__
#pragma clang fp contract(off) reassociate(off)
#endif
    const uint32_t block = nxk_block(type);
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

/* ------------------------------------------------------------------ matrix */

/* Q6_K, 2048 to 12288: the queries, keys, values and gates of the recurrent
 * layers, the largest matrix of a layer. Today's kernels, then the new one. */
static bool nxk_matrix(void) {
    enum { ROWS = 12288, TOKENS = 8, BLOCKS = 8, KEY = 64 * 2048 + 14 };
    if (nxk.only && !strstr("matrix/Q6_K", nxk.only)) return true;
    const uint64_t record = (uint64_t)ROWS * BLOCKS * 210;
    const uint32_t copies = (uint32_t)(nxk.pool / record);
    if (!copies) { printf("FAIL matrix needs a larger pool\n"); return false; }
    q36_gpu_tensor *weights = q36_vk_tensor_alloc_kind_unlocked(copies * record, true, false);
    q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * 65536, true, true), *close = q36_vk_tensor_alloc_kind_unlocked(TOKENS * BLOCKS * 296, true, true);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * 65536, false, true);
    float *want = malloc(TOKENS * ROWS * sizeof *want);
    if (!weights || !in || !close || !out || !want) return false;
    weights->weight_only = true;
    uint32_t *fill = (uint32_t *)weights->data;
    for (uint64_t i = 0; i < copies * record / 4; i++) fill[i] = nxk_random();
    for (uint64_t b = 0; b < (uint64_t)copies * (ROWS / 8) * BLOCKS; b++) for (unsigned r = 0; r < 8; r++) {
        uint32_t *q = fill + b * 420;
        ((uint16_t *)(q + 416))[r] = (uint16_t)(0x0c00 + nxk_random() % 0x0c00);
        /* Rows with the least and the greatest weights and scales there are. */
        if (b / BLOCKS % 97 == 0 && r < 4) for (unsigned j = 0; j < 52; j++) q[8 * j + r] = j < 48 ? (r & 1 ? ~0u : 0) : r & 2 ? 0x7f7f7f7fu : 0x80808080u;
    }
    for (unsigned k = 0; k < TOKENS; k++) for (unsigned b = 0; b < BLOCKS; b++) {
        uint32_t *q = (uint32_t *)in->data + 16384 * k + 74 * b;
        const float scale = (float)(1 + nxk_random() % 1000) * 1e-4f;
        int8_t v[256];
        int16_t sum[16] = {0};
        for (unsigned i = 0; i < 256; i++) {
            v[i] = k == 1 ? (b % 2 ? 127 : -128) : (int8_t)(nxk_random() % 256 - 128);
            sum[i / 16] = (int16_t)(sum[i / 16] + v[i]);
        }
        memcpy(q, &scale, 4);
        q[1] = 0;
        memcpy(q + 2, v, 256);
        memcpy(q + 66, sum, 32);
        nx_wide(14, v, (uint32_t *)in->data + 16384 * k + 1024 + 144 * b);
        memcpy((uint32_t *)close->data + (k * BLOCKS + b) * 74, q, 296);
    }
    static const struct { const char *path; uint32_t key, wave, group, only; bool fresh; } kernels[] = {
        {"vulkan/qwen4_k_pair.spv", Q36_VK_INK_ALT_WEIGHT + KEY, 0, 16, 1, false}, {"vulkan/qwen4_k_pair.spv", 5 * Q36_VK_INK_ALT_WEIGHT + KEY, 0, 16, 2, false},
        {"vulkan/nx_k_rows.spv", KEY, 32, 16, 0, false}, {"vulkan/nx_k_rows.spv", KEY, 64, 16, 0, false},
        {"vulkan/nx_q6_1.spv", 0, 64, 64, 0, true}, {"vulkan/nx_q6_1.spv", 0, 32, 64, 0, true},
        {"vulkan/nx_q6_2.spv", 0, 64, 64, 0, true}, {"vulkan/nx_q6_2.spv", 0, 32, 64, 0, true},
    };
    static const uint32_t counts[] = {1, 2, 3, 4, 8};
    const uint32_t check = (nxk.runs - 1) % 8, last = (nxk.runs - 1) % copies;
    for (unsigned k = 0; k < TOKENS; k++) for (unsigned row = 0; row < ROWS; row++)
        want[k * ROWS + row] = nxk_product(14, fill + last * record / 4, row, BLOCKS, (uint32_t *)in->data + 16384 * k);
    for (unsigned n = 0; n < sizeof counts / sizeof *counts; n++) for (unsigned k = 0; k < sizeof kernels / sizeof *kernels; k++) {
        const uint32_t tokens = counts[n];
        if (kernels[k].only && kernels[k].only != tokens) continue;
        q36_vk_kernel kernel = Q36_VK_KERNEL(kernels[k].path, kernels[k].only ? 5 : 3, kernels[k].fresh ? 12 : 16, 4);
        kernel.tokens = kernels[k].fresh ? tokens : kernels[k].only ? kernels[k].key : (tokens << 22) + kernels[k].key;
        kernel.wave = kernels[k].wave;
        const uint32_t old[4] = {2048, ROWS, BLOCKS * 210, kernels[k].only == 1 ? 0 : 16384}, new[3] = {16384, 1024, 16384};
        static struct nxk_run runs[NXK_RUNS];
        static q36_gpu_tensor from[NXK_RUNS], to[NXK_RUNS];
        const q36_gpu_tensor *x = kernels[k].fresh ? in : close;
        for (uint32_t i = 0; i < nxk.runs; i++) {
            from[i] = nxk_view(weights, i % copies * record, record);
            to[i] = nxk_view(out, (uint64_t)(i % 8) * TOKENS * 65536, TOKENS * 65536);
            runs[i] = (struct nxk_run){&kernel, {&from[i], x, &to[i], x, x}, kernels[k].fresh ? (const void *)new : old, kernels[k].fresh ? sizeof new : sizeof old, {ROWS / kernels[k].group, 1, 1}};
        }
        memset(out->data + (uint64_t)check * TOKENS * 65536, 0, TOKENS * 65536);
        const struct nxk_time t = nxk_time(runs, nxk.runs);
        struct nxk_match m = {0};
        for (unsigned i = 0; i < tokens; i++) {
            const struct nxk_match one = nxk_compare((float *)(out->data + (uint64_t)check * TOKENS * 65536) + 16384 * i, want + i * ROWS, ROWS);
            m.same += one.same, m.of += one.of;
            if (!(one.worst <= m.worst)) m.worst = one.worst;
        }
        const bool right = t.ok && m.worst < 1e-4 && (!kernels[k].fresh || m.same == m.of);
        printf("nxk matrix/Q6_K rows=%u %s wave=%u us=%.2f least=%.2f flow=%.2f MB=%.2f GB/s=%.0f same=%u/%u off=%.1e%s\n", tokens, strrchr(kernels[k].path, 47) + 1,
               kernels[k].wave, t.middle, t.least, t.flow, record * 1e-6, record / t.middle * 1e-3, m.same, m.of, m.worst, right ? "" : " FAIL");
        if (!right) nxk.failed = true;
        q36_vk_kernel_destroy(&kernel);
    }
    free(want);
    q36_vk_tensor_free_unlocked(weights);
    q36_vk_tensor_free_unlocked(in);
    q36_vk_tensor_free_unlocked(close);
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
        {"quant/gate/Q6_K", "vulkan/nx_quant.spv", 2 + 256 * 14, 64, 3, 8, 1024, 14},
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
            const unsigned words = k[i].type == 18 || k[i].type == 14 ? 144 : 136;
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

/* ------------------------------------------------------- hyper-connections */

/* A list of runs that wait for each other where they must. Gives the middle
 * and the least time of the whole list over so many repeats. */
static struct nxk_time nxk_chain(const struct nxk_run *run, uint32_t steps) {
    static struct nxk_run all[NXK_RUNS];
    static double at[NXK_RUNS][2], took[NXK_RUNS];
    uint32_t times = nxk.runs == 1 ? 1 : NXK_RUNS / steps;
    for (uint32_t i = 0; i < times * steps; i++) all[i] = run[i % steps];
    struct nxk_time t = {.ok = nxk_record(all, times * steps, false, at)};
    if (nxk.runs > 1) t.ok = t.ok && nxk_record(all, times * steps, false, at); /* the first one compiles */
    if (!t.ok) return t;
    for (uint32_t i = 0; i < times; i++) took[i] = (at[(i + 1) * steps - 1][1] - at[i * steps][0]) * 1e-3;
    qsort(took, times, sizeof *took, nxk_by_value);
    t.middle = took[times / 2], t.least = took[0];
    return t;
}

static void nxk_say(const char *name, const char *path, uint32_t rows, struct nxk_time t, uint32_t same, uint32_t of, double off) {
    const bool right = t.ok && same == of;
    printf("nxk %s rows=%u %s us=%.2f least=%.2f same=%u/%u off=%.1e%s\n", name, rows, path, t.middle, t.least, same, of, off, right ? "" : " FAIL");
    if (!right) nxk.failed = true;
}

/* One hyper-connection of Qwen4: 4 x 2048 numbers in, normalized, down to 260
 * and up again, mixed to 2048. Today five kernels, then the three new ones. */
static bool nxk_hc(void) {
    enum { TOKENS = 8, ROW = 16384, DOWN = 260, DOWN_BYTES = 8704, UP_BYTES = 272 };
    if (nxk.only && strncmp(nxk.only, "hc", 2)) return true;
    q36_gpu_tensor *down = q36_vk_tensor_alloc_kind_unlocked(DOWN * DOWN_BYTES, true, true), *up = q36_vk_tensor_alloc_kind_unlocked(8192 * UP_BYTES, true, true);
    q36_gpu_tensor *weight = q36_vk_tensor_alloc_kind_unlocked(8192 * 4, true, true), *t[10];
    /* In, normalized, bytes, low, bytes, gates, out: old ones, then new ones */
    enum { IN, XN, Q, LOW, LOWQ, GATES, OUT, XN2, LOW2, OUT2 };
    bool ok = down && up && weight;
    for (unsigned i = 0; i < 10; i++) ok = (t[i] = q36_vk_tensor_alloc_kind_unlocked(TOKENS * ROW * 4, true, true)) != NULL && ok;
    if (!ok) return false;
    for (unsigned i = 0; i < DOWN * DOWN_BYTES; i++) down->data[i] = (uint8_t)((int)(nxk_random() % 255) - 127);
    for (unsigned i = 0; i < 8192 * UP_BYTES; i++) up->data[i] = (uint8_t)((int)(nxk_random() % 255) - 127);
    for (unsigned i = 0; i < DOWN * 256; i++) { const uint16_t d = (uint16_t)(0x0800 + nxk_random() % 0x0800); memcpy(down->data + 34 * i, &d, 2); }
    /* The up matrix is packed: of eight rows and 32 columns first the bytes, then eight scales. */
    for (unsigned i = 0; i < 1024 * 8; i++) for (unsigned j = 0; j < 8; j++) {
        const uint16_t d = (uint16_t)(0x0c00 + nxk_random() % 0x0c00);
        memcpy(up->data + 272 * i + 256 + 2 * j, &d, 2);
    }
    float *in = (float *)t[IN]->data;
    for (unsigned i = 0; i < 8192; i++) ((float *)weight->data)[i] = 0.5f + (float)nxk_random() * 0x1p-32f;
    for (unsigned i = 0; i < TOKENS * ROW; i++) {
        const unsigned block = i % ROW / 32;
        in[i] = 0;
        for (int j = 0; j < 4; j++) in[i] += (float)nxk_random() * 0x1p-31f - 1;
        if (block == 5) in[i] = 0;
        if (block == 70) in[i] *= 1e-25f;
        if (block == 71 && i % 32 == 9) in[i] = 3e4f;
    }
    for (unsigned i = 0; i < 10; i++) if (i != IN) memset(t[i]->data, 0, t[i]->bytes);
    q36_vk_kernel k[] = {
        Q36_VK_KERNEL("vulkan/qwen4_norm64.spv", 6, 32, 1), Q36_VK_KERNEL("vulkan/qwen4_ops_fma.spv", 6, 32, 1),
        Q36_VK_KERNEL("vulkan/qwen4_q8_decode256.spv", 3, 16, 4), Q36_VK_KERNEL("vulkan/qwen4_hc_q8_quant.spv", 3, 12, 6),
        Q36_VK_KERNEL("vulkan/qwen4_hc_q8_up.spv", 5, 16, 4), Q36_VK_KERNEL("vulkan/nx_hc_in.spv", 4, 8, 12),
        Q36_VK_KERNEL("vulkan/nx_hc_out.spv", 5, 4, 20), Q36_VK_KERNEL("vulkan/nx_q8_down.spv", 3, 20, 4),
        Q36_VK_KERNEL("vulkan/nx_q8_down.spv", 3, 20, 4), Q36_VK_KERNEL("vulkan/nx_q8_down.spv", 3, 20, 4),
    };
    enum { NORM, QUANT, OLD_DOWN, LOW_QUANT, OLD_UP, NEW_IN, NEW_OUT, NEW_DOWN, NEW_DOWN2, NEW_DOWN8, KERNELS };
    k[NORM].tokens = 1, k[QUANT].tokens = 21, k[OLD_DOWN].tokens = 256, k[OLD_UP].tokens = 1, k[OLD_UP].wave = 32;
    k[NEW_DOWN].tokens = 1, k[NEW_DOWN2].tokens = 2, k[NEW_DOWN8].tokens = 8;
    for (unsigned i = NEW_IN; i < KERNELS; i++) k[i].wave = 64;
    static const uint32_t norm[8] = {0, 2048, 0, 0, 0, 0, 1, 0}, quant[8] = {20, 8192, 0, 0, 0, 0, 8, 2}, old_down[4] = {8192, DOWN, DOWN_BYTES, DOWN};
    static const uint32_t low_quant[3] = {256, 1, 1}, old_up[4] = {256, 8192, UP_BYTES, 0}, new_in[2] = {ROW, 2304}, new_down[5] = {8192, DOWN, DOWN_BYTES, ROW, 2304};
    static const uint32_t inject[1] = {1};

    /* The present kernels, one row at a time, for the results to compare with. */
    static q36_gpu_tensor row[TOKENS][10];
    struct nxk_time all = {0};
    for (unsigned n = 0; ok && n < TOKENS; n++) {
        for (unsigned i = 0; i < 10; i++) row[n][i] = nxk_view(t[i], (uint64_t)n * (i == Q ? 9216 : ROW * 4), i == Q ? 9216 : ROW * 4);
        q36_gpu_tensor *v = row[n];
        const struct nxk_run old[5] = {
            {&k[NORM], {&v[XN], &v[IN], weight, &v[XN], &v[XN], &v[XN]}, norm, 32, {4, 1, 1}},
            {&k[QUANT], {&v[Q], &v[XN], &v[Q], &v[Q], &v[Q], &v[Q]}, quant, 32, {32, 1, 1}},
            {&k[OLD_DOWN], {down, &v[Q], &v[LOW]}, old_down, 16, {DOWN, 1, 1}},
            {&k[LOW_QUANT], {&v[LOW], &v[LOWQ], &v[GATES]}, low_quant, 12, {1, 1, 1}},
            {&k[OLD_UP], {up, &v[LOWQ], &v[OUT], &v[XN], &v[LOWQ]}, old_up, 16, {256, 1, 1}},
        };
        all = nxk_chain(old, 5);
        if (n == 0) {
            nxk_say("hc/all", "five", 1, all, 0, 0, 0);
            static const char *names[5] = {"hc/norm", "hc/quant", "hc/down", "hc/low", "hc/up"};
            for (unsigned i = 0; i < 5 && nxk.runs > 1; i++) nxk_say(names[i], strrchr(old[i].kernel->path, '/') + 1, 1, nxk_chain(&old[i], 1), 0, 0, 0);
        }
        /* Numbers the fast ways cannot do, for the last two kernels. */
        if (n % 2) {
            static const float odd[8] = {0, -0.0f, 1e-20f, -1e-20f, 380, -380, 1e5f, -1e5f};
            for (unsigned i = 0; i < 8; i++) ((float *)v[LOW].owner->data)[n * ROW + 9 * i + 32 * (n / 2)] = odd[i];
            ((float *)v[LOW].owner->data)[n * ROW + 257] = 1e5f, ((float *)v[LOW].owner->data)[n * ROW + 258] = -420;
            ok = nxk_chain(&old[3], 2).ok;
        }
        ok = ok && all.ok;
    }
    if (!ok) { printf("FAIL hc: the present kernels\n"); return false; }

    /* Norm and bytes. */
    q36_gpu_tensor bytes = nxk_view(t[OUT2], 0, t[OUT2]->bytes);
    struct nxk_run run = {&k[NEW_IN], {t[IN], weight, t[XN2], &bytes}, new_in, 8, {4, TOKENS, 1}}, one = run;
    one.groups[1] = 1;
    struct nxk_time time = nxk_chain(&one, 1), eight = nxk_chain(&run, 1);
    uint32_t same = 0, of = 0;
    for (unsigned n = 0; n < TOKENS; n++) for (unsigned i = 0; i < 8192; i++) same += !memcmp(t[XN2]->data + 4 * (n * ROW + i), t[XN]->data + 4 * (n * ROW + i), 4), of++;
    for (unsigned i = 0; i < TOKENS * 2304; i++) same += ((uint32_t *)t[OUT2]->data)[i] == ((uint32_t *)t[Q]->data)[i], of++;
    nxk_say("hc/in", "nx_hc_in.spv", 1, time, same, of, 0);
    nxk_say("hc/in", "nx_hc_in.spv", TOKENS, eight, same, of, 0);

    /* Down, against the same sums done here. */
    float *want = malloc(TOKENS * DOWN * 4);
    if (!want) return false;
    for (unsigned n = 0; n < TOKENS; n++) for (unsigned r = 0; r < DOWN; r++) {
#ifdef __clang__
#pragma clang fp contract(off) reassociate(off)
#endif
        float sum[64] = {0};
        for (unsigned b = 0; b < 256; b++) {
            const uint32_t *x = (uint32_t *)t[Q]->data + n * 2304 + 9 * b;
            const uint8_t *w = down->data + r * DOWN_BYTES + 34 * b;
            uint16_t d;
            int acc = 0;
            memcpy(&d, w, 2);
            for (unsigned i = 0; i < 32; i++) acc += (int8_t)w[2 + i] * (int)((const int8_t *)(x + 1))[i];
            const float scale = q36_quant_f16_to_f32(d) * q36_quant_f16_to_f32((uint16_t)x[0]);
            sum[b % 64] = fmaf(scale, (float)acc, sum[b % 64]);
        }
        for (unsigned j = 32; j > 0; j /= 2) for (unsigned i = 0; i < j; i++) sum[i] = sum[i] + sum[i + j];
        want[n * DOWN + r] = sum[0];
    }
    for (unsigned i = NEW_DOWN; i < KERNELS; i++) {
        const uint32_t rows = k[i].tokens;
        memset(t[LOW2]->data, 0, t[LOW2]->bytes);
        time = nxk_chain(&(struct nxk_run){&k[i], {down, t[Q], t[LOW2]}, new_down, 20, {DOWN, 1, 1}}, 1);
        struct nxk_match m = {0};
        for (uint32_t n = 0; n < rows; n++) {
            const struct nxk_match a = nxk_compare((float *)t[LOW2]->data + n * ROW, want + n * DOWN, DOWN);
            /* Even rows of the present kernel's result still are what it gave. */
            const struct nxk_match b = nxk_compare((float *)t[LOW2]->data + n * ROW, (float *)t[LOW]->data + n * ROW, DOWN);
            m.same += a.same, m.of += a.of;
            if (n % 2 == 0 && !(b.worst <= m.worst)) m.worst = b.worst;
        }
        if (!(m.worst < 1e-4)) time.ok = false;
        nxk_say("hc/down", "nx_q8_down.spv", rows, time, m.same, m.of, m.worst);
    }
    free(want);

    /* Quantize, up and mix. */
    memset(t[XN2]->data, 0, t[XN2]->bytes);
    run = (struct nxk_run){&k[NEW_OUT], {up, t[LOW], t[OUT2], t[XN], t[XN2]}, inject, 4, {128, TOKENS, 1}}, one = run;
    one.groups[1] = 1;
    time = nxk_chain(&one, 1), eight = nxk_chain(&run, 1);
    same = of = 0;
    for (unsigned n = 0; n < TOKENS; n++) {
        for (unsigned i = 0; i < 2048; i++) same += !memcmp(t[OUT2]->data + 4 * (n * ROW + i), t[OUT]->data + 4 * (n * ROW + i), 4), of++;
        for (unsigned i = 0; i < 4; i++) same += !memcmp(t[XN2]->data + 4 * (n * ROW + i), t[GATES]->data + 4 * (n * ROW + i), 4), of++;
    }
    nxk_say("hc/out", "nx_hc_out.spv", 1, time, same, of, 0);
    nxk_say("hc/out", "nx_hc_out.spv", TOKENS, eight, same, of, 0);

    /* All of it. */
    for (unsigned n = 1; n <= 8; n *= n == 2 ? 4 : 2) {
        const struct nxk_run new[3] = {
            {&k[NEW_IN], {t[IN], weight, t[XN2], t[Q]}, new_in, 8, {4, n, 1}},
            {&k[n == 1 ? NEW_DOWN : n == 2 ? NEW_DOWN2 : NEW_DOWN8], {down, t[Q], t[LOW2]}, new_down, 20, {DOWN, 1, 1}},
            {&k[NEW_OUT], {up, t[LOW2], t[OUT2], t[XN2], t[GATES]}, inject, 4, {128, n, 1}},
        };
        if (nxk.runs > 1) nxk_say("hc/all", "three", n, nxk_chain(new, 3), 0, 0, 0);
    }
    for (unsigned i = 0; i < KERNELS; i++) q36_vk_kernel_destroy(&k[i]);
    for (unsigned i = 0; i < 10; i++) q36_vk_tensor_free_unlocked(t[i]);
    q36_vk_tensor_free_unlocked(down);
    q36_vk_tensor_free_unlocked(up);
    q36_vk_tensor_free_unlocked(weight);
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
    const bool ok = nxk_reads() && nxk_quant() && nxk_hc() && nxk_matrix() && nxk_experts();
    pthread_mutex_unlock(&q36_vk_mu);
    printf("kernels: %s\n", ok && !nxk.failed ? "all right" : "FAIL");
    return ok && !nxk.failed ? 0 : 1;
}
