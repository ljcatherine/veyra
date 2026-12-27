/* The kernel laboratory, for q36_vulkan.c, which includes it: runs kernels alone
 * on made-up tensors of the real sizes, times them on the GPU and compares every
 * result with the same sum done here. Nothing is read from a model.
 *
 * A line for each: the middle and the shortest time between two barriers, the
 * time per run when eight follow each other without one, the weights read, and
 * how many of the results have exactly the bits of the reference.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { VYK_RUNS = 64, VYK_BUFFERS = 8 };

static struct {
    uint32_t runs, seed;
    const char *only;
    uint64_t pool;
    bool failed;
} vyk;

static uint32_t vyk_random(void) {
    vyk.seed ^= vyk.seed << 13, vyk.seed ^= vyk.seed >> 17, vyk.seed ^= vyk.seed << 5;
    return vyk.seed;
}

static int vyk_by_value(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

struct vyk_time { double middle, least, flow; bool ok; };

/* A run of a kernel: its tensors and its groups. */
struct vyk_run { q36_vk_kernel *kernel; const q36_gpu_tensor *b[VYK_BUFFERS]; const void *push; uint32_t bytes, groups[3]; };

/* What to put before each dispatch, if not the engine's own barriers: nothing, the
 * engine's barrier, one that only waits, one that also makes the caches of the
 * shaders read again. The last two are right only between reads. */
enum { VYK_NOTHING, VYK_ENGINE, VYK_WAIT, VYK_READ };
static const uint8_t *vyk_before;

static bool vyk_barrier(uint8_t kind) {
    VkCommandBuffer cmd;
    if (kind == VYK_ENGINE) q36_vk_hazard_all = true;
    if (kind != VYK_WAIT && kind != VYK_READ) return true;
    if (!q36_vk_begin_batch_unlocked(&cmd)) return false;
    const VkMemoryBarrier read = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, kind == VYK_READ, &read, 0, NULL, 0, NULL);
    q36_vk_hazard_reset();
    return true;
}

/* Records runs, waits, and gives when each began and ended, in nanoseconds. */
static bool vyk_record(const struct vyk_run *run, uint32_t count, bool apart, double (*at)[2]) {
    bool ok = q36_vk_flush_unlocked() && q36_vk.prof_kernel && 2 * count <= Q36_VK_PROF_QUERY_CAP;
    for (uint32_t i = 0; ok && i < count; i++) {
        if (vyk_before) ok = vyk_barrier(vyk_before[i]);
        else if (apart) q36_vk_hazard_all = true;
        if (!ok) break;
        ok = q36_vk_run_unlocked("vyk", run[i].kernel, run[i].b, run[i].push, run[i].bytes, run[i].groups[0], run[i].groups[1], run[i].groups[2]);
    }
    ok = q36_vk_flush_unlocked() && ok;
    static uint64_t ticks[2 * VYK_RUNS][2];
    if (!ok || vkGetQueryPoolResults(q36_vk.device, q36_vk.query_pool, 0, 2 * count, sizeof ticks[0] * 2 * count, ticks, sizeof ticks[0],
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS) return false;
    for (uint32_t i = 0; i < 2 * count; i++) {
        if (!ticks[i][1]) return false;
        at[i / 2][i % 2] = (double)(ticks[i][0] - ticks[0][0]) * q36_vk.props.limits.timestampPeriod;
    }
    return true;
}

static struct vyk_time vyk_time(const struct vyk_run *run, uint32_t count) {
    static double at[VYK_RUNS][2], took[VYK_RUNS];
    struct vyk_time t = {.ok = true};
    if (count == 1) { /* only the results matter */
        t.ok = vyk_record(run, 1, true, at);
        t.middle = t.least = t.flow = at[0][1] * 1e-3;
        return t;
    }
    vyk_record(run, 2, true, at); /* pipelines, and memory touched for the first time */
    if (!vyk_record(run, count, true, at)) return (struct vyk_time){0};
    for (uint32_t i = 0; i < count; i++) took[i] = (at[i][1] - at[i][0]) * 1e-3;
    qsort(took, count, sizeof *took, vyk_by_value);
    t.middle = took[count / 2], t.least = took[0];
    double flow[VYK_RUNS / 8 + 1];
    uint32_t n = 0;
    for (uint32_t i = 0; i + 8 <= count; i += 8, n++) {
        /* Eight runs, each with tensors of its own to write. */
        if (!vyk_record(run + i, 8, false, at)) return (struct vyk_time){0};
        double last = 0;
        for (uint32_t j = 0; j < 8; j++) if (at[j][1] > last) last = at[j][1];
        flow[n] = last * 1e-3 / 8;
    }
    qsort(flow, n, sizeof *flow, vyk_by_value);
    t.flow = n ? flow[n / 2] : 0;
    return t;
}

struct vyk_match { uint32_t same, of; double worst; };
static struct vyk_match vyk_compare(const float *got, const float *want, uint32_t n) {
    struct vyk_match m = {.of = n};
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

static q36_gpu_tensor vyk_view(q36_gpu_tensor *t, uint64_t offset, uint64_t bytes) {
    return (q36_gpu_tensor){.owner = t, .offset = offset, .bytes = bytes};
}

/* ----------------------------------------------------------------- experts */

static uint32_t vyk_block(uint32_t type) { return type == 14 ? 210 : vy_expert_block(type); }

/* The weights of row r of eight in a packed block, times their group's factor, and what is taken off 16 of them. d: the
 * scale of each quarter. */
static void vyk_row(uint32_t type, const uint32_t *q, unsigned r, int w[256], float d[4], int least[16], float *dmin) {
    const uint32_t bytes = vyk_block(type);
    const uint16_t *half = (const uint16_t *)(q + 2 * bytes - 4);
    memset(least, 0, 16 * sizeof *least);
    *dmin = 0;
    if (type == 10 || type == 11 || type == 42) {
        uint8_t b[110];
        for (unsigned j = 0; j < bytes / 4; j++) memcpy(b + 4 * j, q + 8 * j + r, 4);
        for (unsigned g = 0; g < 4; g++) {
            uint16_t h = half[r];
            if (type == 10) memcpy(&h, b + 80, 2);
            if (type == 42) memcpy(&h, b + 2 * g, 2);
            d[g] = q36_quant_f16_to_f32(h);
        }
        if (type == 10) *dmin = q36_quant_f16_to_f32((uint16_t)(b[82] | b[83] << 8)); /* and d in front of it */
        for (unsigned i = 0; i < 256; i++) {
            const unsigned s = i / 16, at = 16 * (i / 64) + i % 16, shift = 2 * (s % 4);
            if (type == 42) w[i] = (b[8 + i / 4] >> (2 * (i % 4)) & 3) - 1;
            else if (type == 10) w[i] = (b[16 + at] >> shift & 3) * (b[s] & 15), least[s] = b[s] >> 4;
            else {
                const int scale = (int)((b[96 + s % 8] >> (4 * (s / 8)) & 15) | (b[104 + s % 4] >> (2 * (s / 4)) & 3) << 4) - 32;
                w[i] = ((b[32 + at] >> shift & 3) + 4 * (b[i % 32] >> (i / 32) & 1) - 4) * scale;
            }
        }
        return;
    }
    if (type == 18 || type == 21) {
        d[0] = q36_quant_f16_to_f32(half[r]);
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
        d[0] = q36_quant_f16_to_f32(half[r]);
        for (unsigned g = 0; g < 8; g++) for (unsigned j = 0; j < 32; j++) {
            const int low = b[64 * (g / 4) + 32 * (g % 2) + j] >> (4 * (g % 4 / 2)) & 15, high = b[128 + 32 * (g / 4) + j] >> (2 * (g % 4)) & 3;
            w[32 * g + j] = (int8_t)b[192 + 2 * g + j / 16] * ((low | high << 4) - 32);
        }
        return;
    }
    static const int map[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    uint8_t b[144] = {0};
    for (unsigned j = 0; j < bytes / 4; j++) memcpy(b + 4 * j, q + 8 * j + r, 4);
    uint16_t h[2];
    memcpy(h, b, 4);
    d[0] = q36_quant_f16_to_f32(h[0]);
    for (unsigned g = 0; g < 8; g++) {
        int factor;
        if (type == 23) factor = (int)((b[4 + g / 2] >> (4 * (g % 2)) & 15) | (h[1] >> (2 * g) & 3) << 4) - 32;
        else if (g < 4) factor = b[4 + g] & 63, least[2 * g] = b[8 + g] & 63;
        else factor = (b[12 + g - 4] & 15) | (b[4 + g - 4] >> 6) << 4, least[2 * g] = (b[12 + g - 4] >> 4) | (b[8 + g - 4] >> 6) << 4;
        least[2 * g + 1] = least[2 * g];
        for (unsigned j = 0; j < 32; j++) {
            if (type == 23) w[32 * g + j] = factor * map[b[8 + 16 * g + j % 16] >> (j < 16 ? 0 : 4) & 15];
            else w[32 * g + j] = factor * (b[16 + 32 * (g / 2) + j] >> (4 * (g % 2)) & 15);
        }
    }
    if (type == 12) *dmin = q36_quant_f16_to_f32(h[1]);
}

/* The activations of 256 columns as vy_expert.comp reads them: halfword pairs
 * in the order of its products, and what the bias of the weights adds. */
static void vy_wide(uint32_t type, const int8_t *x, uint32_t *out) {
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
        else if (type == 14) for (unsigned q = 0; q < 2; q++) out[128 + 2 * g + q] = (uint32_t)((-32 * half[q][0] - 1) & 0xffff) | (uint32_t)(-32 * half[q][1] - 1) << 16;
        else if (type == 21) out[128 + g] = (uint32_t)(-15 * (half[0][0] + half[1][0]) & 0xffff) | (uint32_t)(-15 * (half[0][1] + half[1][1])) << 16;
        else out[128 + g] = (uint32_t)(half[0][0] + half[0][1] + half[1][0] + half[1][1]);
        if (type != 18 && type != 14) out[136 + g] = 0;
    }
}

/* One row of an expert times one input: what every kernel must give. The
 * console's build may reorder sums, which would make its own reference wrong. */
static float vyk_product(uint32_t type, const uint32_t *base, uint32_t row, uint32_t blocks, const uint32_t *x) {
#ifdef __clang__
#pragma clang fp contract(off) reassociate(off)
#endif
    const uint32_t block = vyk_block(type);
    float sum = 0, less = 0;
    for (unsigned b = 0; b < blocks; b++) {
        int w[256], least[16], acc = 0, mins = 0;
        float d[4], dmin, xd;
        vyk_row(type, base + (uint64_t)(row / 8 * blocks + b) * 2 * block, row % 8, w, d, least, &dmin);
        memcpy(&xd, x + 74 * b, 4);
        const int8_t *v = (const int8_t *)(x + 74 * b + 2);
        for (unsigned i = 0; i < 256; i++) {
            acc += w[i] * v[i], mins += least[i / 16] * v[i];
            if (type == 42 && i % 64 == 63 && i < 255) { /* every quarter has its own scale */
                const float ds = d[i / 64] * xd;
                sum = fmaf(ds, (float)acc, sum), acc = 0;
            }
        }
        const float ds = d[type == 42 ? 3 : 0] * xd, ms = dmin * xd;
        sum = fmaf(ds, (float)acc, sum);
        less = fmaf(ms, (float)mins, less);
    }
    const float v = sum - less;
    return v * (type == 18 ? 0.25f : 1);
}

static const char *vyk_type(uint32_t type) {
    return type == 18 ? "IQ3_XXS" : type == 21 ? "IQ3_S" : type == 23 ? "IQ4_XS" : type == 12 ? "Q4_K" : type == 10 ? "Q2_K" : type == 11 ? "Q3_K" : type == 42 ? "Q2_0" : "?";
}

static bool vyk_experts(void) {
    static const uint32_t types[] = {18, 21, 23, 12, 10, 11, 42}, token_counts[] = {1, 2, 8};
    enum { TOKENS = 8 };
    q36_gpu_tensor *weights = q36_vk_tensor_alloc_kind_unlocked(vyk.pool, true, false);
    q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * 65536, true, true);
    q36_gpu_tensor *ids = q36_vk_tensor_alloc_kind_unlocked((uint64_t)TOKENS * 65536 + 65536, true, true);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * 131072, false, true);
    float *want = malloc(TOKENS * 131072);
    if (!weights || !in || !ids || !out || !want) return false;
    weights->weight_only = true;
    uint32_t *fill = (uint32_t *)weights->data;
    bool filled = false;
    for (unsigned t = 0; t < sizeof types / sizeof *types; t++) for (unsigned down = 0; down < 2; down++) {
        const uint32_t type = types[t], block = vy_expert_block(type), width = down ? 512 : 2048, rows = down ? 2048 : 512, blocks = width / 256;
        char name[64];
        snprintf(name, sizeof name, "experts/%s/%s", vyk_type(type), down ? "down" : "gate");
        if (vyk.only && !strstr(name, vyk.only)) continue;
        const uint64_t record = (uint64_t)rows * blocks * block, slots = vyk.pool / record;
        if (slots < 16) { printf("FAIL %s needs a larger pool\n", name); return false; }
        if (!filled) for (uint64_t i = 0; i < vyk.pool / 4; i++) fill[i] = vyk_random();
        filled = true;
        /* A block's own scale must be a sane number. Any other bits will do. */
        for (uint64_t b = 0; b < slots * (rows / 8) * blocks; b++) {
            uint32_t *q = fill + b * 2 * block;
            for (unsigned r = 0; r < 8; r++) {
                const uint32_t d = 0x0c00 + vyk_random() % 0x0c00, m = 0x0c00 + vyk_random() % 0x0c00;
                if (type == 23) q[r] = (q[r] & 0xffff0000u) | d;
                else if (type == 12) q[r] = d | m << 16;
                else if (type == 10) q[160 + r] = d | m << 16;
                else if (type == 42) q[r] = d | m << 16, q[8 + r] = m | d << 16;
                else ((uint16_t *)(q + 2 * block - 4))[r] = (uint16_t)d;
            }
        }
        for (unsigned k = 0; k < TOKENS; k++) {
            uint32_t *x = (uint32_t *)in->data + 16384 * k;
            for (unsigned path = 0; path < (down ? 8 : 1); path++) for (unsigned b = 0; b < blocks; b++) {
                uint32_t *q = x + (path * blocks + b) * 74;
                const float scale = (float)(1 + vyk_random() % 1000) * 1e-4f;
                memcpy(q, &scale, 4);
                int8_t *v = (int8_t *)(q + 1);
                int16_t *sum = (int16_t *)(q + 65);
                memset(sum, 0, 36);
                for (unsigned i = 0; i < 256; i++) v[i] = (int8_t)(vyk_random() % 255 - 127);
                /* As ggml's q8_K: a float, 256 bytes, 16 halfwords, here with a word between. */
                memmove(v + 4, v, 256);
                memset(v, 0, 4);
                v += 4, sum += 2;
                for (unsigned i = 0; i < 256; i++) sum[i / 16] = (int16_t)(sum[i / 16] + v[i]);
                vy_wide(type, v, x + (down ? 2048 : 1024) + (path * blocks + b) * 144);
            }
        }
        uint32_t *slot = (uint32_t *)ids->data;
        for (unsigned i = 0; i < TOKENS * 16384 + 16384; i++) slot[i] = vyk_random() % slots;
        const struct { const char *path; uint32_t key, wave, local; const char *only; } kernels[] = {
            {"vulkan/quant_matvec_vy.spv", ((type >= 10 && type <= 14) || type == 23 || type == 42 ? 3 : 2) * Q36_VK_INK_ALT_WEIGHT + 64 * width + type, 0, 8, NULL},
            {"vulkan/vy_expert_18s.spv", width, 64, 512 / blocks, "IQ3_XXS"}, {"vulkan/vy_expert_18s.spv", width, 32, 512 / blocks, "IQ3_XXS"},
            {"vulkan/vy_expert_21s.spv", width, 64, 512 / blocks, "IQ3_S"}, {"vulkan/vy_expert_21s.spv", width, 32, 512 / blocks, "IQ3_S"},
            {"vulkan/vy_expert_23s.spv", width, 64, 512 / blocks, "IQ4_XS"}, {"vulkan/vy_expert_23s.spv", width, 32, 512 / blocks, "IQ4_XS"},
            {"vulkan/vy_expert_12s.spv", width, 64, 512 / blocks, "Q4_K"}, {"vulkan/vy_expert_12s.spv", width, 32, 512 / blocks, "Q4_K"},
            {"vulkan/vy_expert_18.spv", width, 64, 128, "IQ3_XXS"}, {"vulkan/vy_expert_18.spv", width, 32, 128, "IQ3_XXS"},
            {"vulkan/vy_expert_18w.spv", width, 64, 128, "IQ3_XXS"}, {"vulkan/vy_expert_18w.spv", width, 32, 128, "IQ3_XXS"},
            {"vulkan/vy_expert_21.spv", width, 64, 128, "IQ3_S"}, {"vulkan/vy_expert_21.spv", width, 32, 128, "IQ3_S"},
            {"vulkan/vy_expert_23.spv", width, 64, 128, "IQ4_XS"}, {"vulkan/vy_expert_23.spv", width, 32, 128, "IQ4_XS"},
            {"vulkan/vy_expert_12.spv", width, 64, 128, "Q4_K"}, {"vulkan/vy_expert_12.spv", width, 32, 128, "Q4_K"},
        };
        q36_gpu_tensor *tables = type == 21 ? q36_vk_iq_tables_unlocked() : q36_vk_ink_tables_unlocked();
        if (!tables) return false;
        bool have = false;
        const uint32_t check = (vyk.runs - 1) % 8; /* where the last run writes */
        for (unsigned k = 0; k < sizeof kernels / sizeof *kernels; k++) {
            if ((kernels[k].only || getenv("VYK_NEW")) && strcmp(kernels[k].only ? kernels[k].only : "", vyk_type(type))) continue;
            q36_vk_kernel kernel = Q36_VK_KERNEL(kernels[k].path, 5, 28, 4);
            kernel.tokens = kernels[k].key;
            kernel.wave = kernels[k].wave;
            for (unsigned n = 0; n < 3; n++) {
                const uint32_t tokens = token_counts[n];
                const uint32_t push[7] = {width, rows, blocks * block, down ? 2 : 1, (uint32_t)record, 0, (uint32_t)slots};
                static struct vyk_run runs[VYK_RUNS];
                static q36_gpu_tensor id[VYK_RUNS], to[VYK_RUNS];
                for (uint32_t i = 0; i < vyk.runs; i++) {
                    id[i] = vyk_view(ids, 256 * i, (uint64_t)TOKENS * 65536);
                    to[i] = vyk_view(out, (uint64_t)(i % 8) * TOKENS * 131072, TOKENS * 131072);
                    runs[i] = (struct vyk_run){&kernel, {weights, in, &to[i], tables, &id[i]}, push, sizeof push, {rows / kernels[k].local, 8, tokens}};
                }
                memset(out->data + (uint64_t)check * TOKENS * 131072, 0, TOKENS * 131072);
                const struct vyk_time t = vyk_time(runs, vyk.runs);
                if (!t.ok) { printf("FAIL %s %s\n", name, kernels[k].path); vyk.failed = true; q36_vk_kernel_destroy(&kernel); break; }
                /* The reference, once for all kernels and as many tokens as the last count has. */
                const uint32_t stride = down ? 32768 : 16384;
                for (unsigned k2 = 0; !have && k2 < TOKENS; k2++) for (unsigned path = 0; path < 8; path++) {
                    const uint32_t *base = fill + (uint64_t)slot[64 * (vyk.runs - 1) + 16384 * k2 + path] * record / 4;
                    const uint32_t *x = (uint32_t *)in->data + 16384 * k2 + (down ? path * blocks * 74 : 0);
                    for (unsigned row = 0; row < rows; row++) want[k2 * 32768 + path * rows + row] = vyk_product(type, base, row, blocks, x);
                }
                have = true;
                struct vyk_match m = {0};
                for (unsigned k2 = 0; k2 < tokens; k2++) {
                    const struct vyk_match one = vyk_compare((float *)(out->data + (uint64_t)check * TOKENS * 131072) + k2 * stride, want + k2 * 32768, 8 * rows);
                    m.same += one.same, m.of += one.of;
                    if (!(one.worst <= m.worst)) m.worst = one.worst;
                }
                const double bytes = (double)record * 8 * tokens;
                printf("vyk %s rows=%u %s wave=%u us=%.2f least=%.2f flow=%.2f MB=%.2f GB/s=%.0f same=%u/%u off=%.1e\n", name, tokens,
                       strrchr(kernels[k].path, '/') + 1, kernels[k].wave, t.middle, t.least, t.flow, bytes * 1e-6, bytes / t.flow * 1e-3, m.same, m.of, m.worst);
                if (!(m.worst < 1e-4)) vyk.failed = true;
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
static bool vyk_matrix(void) {
    enum { ROWS = 12288, TOKENS = 8, BLOCKS = 8, KEY = 64 * 2048 + 14 };
    if (vyk.only && !strstr("matrix/Q6_K", vyk.only)) return true;
    const uint64_t record = (uint64_t)ROWS * BLOCKS * 210;
    const uint32_t copies = (uint32_t)(vyk.pool / record);
    if (!copies) { printf("FAIL matrix needs a larger pool\n"); return false; }
    q36_gpu_tensor *weights = q36_vk_tensor_alloc_kind_unlocked(copies * record, true, false);
    q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * 65536, true, true), *close = q36_vk_tensor_alloc_kind_unlocked(TOKENS * BLOCKS * 296, true, true);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * 65536, false, true);
    float *want = malloc(TOKENS * ROWS * sizeof *want);
    if (!weights || !in || !close || !out || !want) return false;
    weights->weight_only = true;
    uint32_t *fill = (uint32_t *)weights->data;
    for (uint64_t i = 0; i < copies * record / 4; i++) fill[i] = vyk_random();
    for (uint64_t b = 0; b < (uint64_t)copies * (ROWS / 8) * BLOCKS; b++) for (unsigned r = 0; r < 8; r++) {
        uint32_t *q = fill + b * 420;
        ((uint16_t *)(q + 416))[r] = (uint16_t)(0x0c00 + vyk_random() % 0x0c00);
        /* Rows with the least and the greatest weights and scales there are. */
        if (b / BLOCKS % 97 == 0 && r < 4) for (unsigned j = 0; j < 52; j++) q[8 * j + r] = j < 48 ? (r & 1 ? ~0u : 0) : r & 2 ? 0x7f7f7f7fu : 0x80808080u;
    }
    for (unsigned k = 0; k < TOKENS; k++) for (unsigned b = 0; b < BLOCKS; b++) {
        uint32_t *q = (uint32_t *)in->data + 16384 * k + 74 * b;
        const float scale = (float)(1 + vyk_random() % 1000) * 1e-4f;
        int8_t v[256];
        int16_t sum[16] = {0};
        for (unsigned i = 0; i < 256; i++) {
            v[i] = k == 1 ? (b % 2 ? 127 : -128) : (int8_t)(vyk_random() % 256 - 128);
            sum[i / 16] = (int16_t)(sum[i / 16] + v[i]);
        }
        memcpy(q, &scale, 4);
        q[1] = 0;
        memcpy(q + 2, v, 256);
        memcpy(q + 66, sum, 32);
        vy_wide(14, v, (uint32_t *)in->data + 16384 * k + 1024 + 144 * b);
        memcpy((uint32_t *)close->data + (k * BLOCKS + b) * 74, q, 296);
    }
    static const struct { const char *path; uint32_t key, wave, group, only; bool fresh; } kernels[] = {
        {"vulkan/qwen4_k_pair.spv", Q36_VK_INK_ALT_WEIGHT + KEY, 0, 16, 1, false}, {"vulkan/qwen4_k_pair.spv", 5 * Q36_VK_INK_ALT_WEIGHT + KEY, 0, 16, 2, false},
        {"vulkan/vy_k_rows.spv", KEY, 32, 16, 0, false}, {"vulkan/vy_k_rows.spv", KEY, 64, 16, 0, false},
        {"vulkan/vy_q6_1.spv", 0, 64, 64, 0, true}, {"vulkan/vy_q6_1.spv", 0, 32, 64, 0, true},
        {"vulkan/vy_q6_2.spv", 0, 64, 64, 0, true}, {"vulkan/vy_q6_2.spv", 0, 32, 64, 0, true},
    };
    static const uint32_t counts[] = {1, 2, 3, 4, 8};
    const uint32_t check = (vyk.runs - 1) % 8, last = (vyk.runs - 1) % copies;
    for (unsigned k = 0; k < TOKENS; k++) for (unsigned row = 0; row < ROWS; row++)
        want[k * ROWS + row] = vyk_product(14, fill + last * record / 4, row, BLOCKS, (uint32_t *)in->data + 16384 * k);
    for (unsigned n = 0; n < sizeof counts / sizeof *counts; n++) for (unsigned k = 0; k < sizeof kernels / sizeof *kernels; k++) {
        const uint32_t tokens = counts[n];
        if (kernels[k].only && kernels[k].only != tokens) continue;
        q36_vk_kernel kernel = Q36_VK_KERNEL(kernels[k].path, kernels[k].only ? 5 : 3, kernels[k].fresh ? 12 : 16, 4);
        kernel.tokens = kernels[k].fresh ? tokens : kernels[k].only ? kernels[k].key : (tokens << 22) + kernels[k].key;
        kernel.wave = kernels[k].wave;
        const uint32_t old[4] = {2048, ROWS, BLOCKS * 210, kernels[k].only == 1 ? 0 : 16384}, new[3] = {16384, 1024, 16384};
        static struct vyk_run runs[VYK_RUNS];
        static q36_gpu_tensor from[VYK_RUNS], to[VYK_RUNS];
        const q36_gpu_tensor *x = kernels[k].fresh ? in : close;
        for (uint32_t i = 0; i < vyk.runs; i++) {
            from[i] = vyk_view(weights, i % copies * record, record);
            to[i] = vyk_view(out, (uint64_t)(i % 8) * TOKENS * 65536, TOKENS * 65536);
            runs[i] = (struct vyk_run){&kernel, {&from[i], x, &to[i], x, x}, kernels[k].fresh ? (const void *)new : old, kernels[k].fresh ? sizeof new : sizeof old, {ROWS / kernels[k].group, 1, 1}};
        }
        memset(out->data + (uint64_t)check * TOKENS * 65536, 0, TOKENS * 65536);
        const struct vyk_time t = vyk_time(runs, vyk.runs);
        struct vyk_match m = {0};
        for (unsigned i = 0; i < tokens; i++) {
            const struct vyk_match one = vyk_compare((float *)(out->data + (uint64_t)check * TOKENS * 65536) + 16384 * i, want + i * ROWS, ROWS);
            m.same += one.same, m.of += one.of;
            if (!(one.worst <= m.worst)) m.worst = one.worst;
        }
        const bool right = t.ok && m.worst < 1e-4 && (!kernels[k].fresh || m.same == m.of);
        printf("vyk matrix/Q6_K rows=%u %s wave=%u us=%.2f least=%.2f flow=%.2f MB=%.2f GB/s=%.0f same=%u/%u off=%.1e%s\n", tokens, strrchr(kernels[k].path, 47) + 1,
               kernels[k].wave, t.middle, t.least, t.flow, record * 1e-6, record / t.middle * 1e-3, m.same, m.of, m.worst, right ? "" : " FAIL");
        if (!right) vyk.failed = true;
        q36_vk_kernel_destroy(&kernel);
    }
    free(want);
    q36_vk_tensor_free_unlocked(weights);
    q36_vk_tensor_free_unlocked(in);
    q36_vk_tensor_free_unlocked(close);
    q36_vk_tensor_free_unlocked(out);
    return true;
}

/* The Q8_0 matrices of a layer: the queries of attention, what leaves attention
 * or the recurrence, and the shared expert. The present kernels add in eight lanes
 * for each block, the new one adds whole blocks: each must have its own bits. */
struct vyk_q8 { const char *name; uint32_t blocks, rows; bool packed, glu; };

static float vyk_q8_row(const struct vyk_q8 *s, const uint8_t *w, unsigned row, const uint32_t *x, bool fresh) {
    const unsigned lanes = !fresh || s->packed ? 8 : 64;
    float lane[64] = {0};
    for (unsigned b = 0; b < s->blocks; b++) {
        const uint8_t *tile = w + (row / 8 * s->blocks + b) * 272, *own = w + (row * s->blocks + b) * 34;
        const int8_t *u = (const int8_t *)(s->packed ? tile + 32 * (row % 8) : own + 2), *v = (const int8_t *)(x + 9 * b + 1);
        uint16_t half;
        memcpy(&half, s->packed ? tile + 256 + 2 * (row % 8) : own, 2);
        const float d = q36_quant_f16_to_f32(half) * q36_quant_f16_to_f32((uint16_t)x[9 * b]);
        int sum[8] = {0}, total = 0;
        for (unsigned i = 0; i < 32; i++) sum[i / 4] += u[i] * v[i], total += u[i] * v[i];
        if (fresh) lane[b % lanes] = fmaf(d, (float)total, lane[b % lanes]);
        else for (unsigned i = 0; i < 8; i++) lane[i] = fmaf(d, (float)sum[i], lane[i]);
    }
    for (unsigned j = lanes / 2; j; j /= 2) for (unsigned i = 0; i < j; i++) lane[i] += lane[i + j];
    return lane[0];
}

static float vyk_silu(float x) { /* q36.c has it for the CPU */
    const float e = 0 - x, z = fmaf(e, 0x1.715476p+0f, 0x1.8p23f), n = z - 0x1.8p23f;
    const float r = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, e)), rr = r * r;
    uint32_t bits;
    memcpy(&bits, &z, 4);
    bits = (bits << 23) + 0x3f800000u;
    float k;
    memcpy(&k, &bits, 4);
    const float c = fmaf(fmaf(0x1.0e4020p-7f, r, 0x1.573e2ep-5f), rr, fmaf(0x1.555e66p-3f, r, 0x1.fffdb6p-2f));
    return x / (1 + fmaf(fmaf(c, rr, 0x1.ffffecp-1f * r), k, k));
}

static bool vyk_matrix_q8(void) {
    enum { TOKENS = 8, RAW = 1, WIDE = 2, DOWN = 4, GLU = 8 };
    static const struct vyk_q8 shapes[] = {{"query", 64, 8192, false, false}, {"out", 128, 2048, false, false}, {"shared-down", 16, 2048, true, false}, {"shared-glu", 64, 512, false, true}};
    /* rows of activations it is for (0: any), rows of the matrix for each group, whether rows of activations are groups */
    static const struct { const char *path; uint32_t shapes, only, tokens, group; bool each, fresh; } kernels[] = {
        {"vulkan/qwen4_q8_pair.spv", RAW | WIDE, 1, 1, 8, false, false}, {"vulkan/qwen4_q8_pair.spv", RAW | WIDE, 2, 2, 8, false, false},
        {"vulkan/qwen4_q8.spv", RAW | WIDE, 3, 3, 1, false, false}, {"vulkan/qwen4_q8.spv", RAW | WIDE, 4, 4, 1, false, false}, {"vulkan/qwen4_q8.spv", RAW | WIDE, 8, 8, 8, false, false},
        {"vulkan/qwen4_q8_packed_pair.spv", DOWN, 1, 1, 8, false, false}, {"vulkan/qwen4_q8_packed_pair.spv", DOWN, 2, 2, 8, false, false},
        {"vulkan/qwen4_q8_packed_batch.spv", DOWN, 3, 3, 1, false, false}, {"vulkan/qwen4_q8_packed_batch.spv", DOWN, 4, 4, 1, false, false}, {"vulkan/qwen4_q8_packed_batch.spv", DOWN, 8, 8, 8, false, false},
        {"vulkan/qwen4_shared_q8.spv", GLU, 1, 1, 1, true, false}, {"vulkan/qwen4_shared_q8_pair.spv", GLU, 2, 2, 4, false, false},
        {"vulkan/qwen4_shared_q8.spv", GLU, 3, 1, 1, true, false}, {"vulkan/qwen4_shared_q8.spv", GLU, 4, 1, 1, true, false}, {"vulkan/qwen4_shared_q8.spv", GLU, 8, 8, 4, false, false},
        {"vulkan/vy_q8_64.spv", RAW, 0, 0, 1, false, true}, {"vulkan/vy_q8_64_2.spv", RAW, 0, 0, 2, false, true}, {"vulkan/vy_q8_128.spv", WIDE, 0, 0, 1, false, true},
        {"vulkan/vy_q8_packed.spv", DOWN, 0, 0, 8, false, true}, {"vulkan/vy_q8_glu.spv", GLU, 0, 0, 1, false, true},
    };
    static const uint32_t counts[] = {1, 2, 3, 4, 8};
    const bool one = vyk.only && !strncmp(vyk.only, "matrix/Q8_0/", 12);
    if (vyk.only && !one && !strstr("matrix/Q8_0", vyk.only)) return true;
    for (unsigned s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        const struct vyk_q8 *shape = &shapes[s];
        if (one && strcmp(vyk.only + 12, shape->name)) continue;
        const uint32_t blocks = shape->blocks, rows = shape->rows;
        const uint64_t half = (uint64_t)rows * blocks * 34, record = half << shape->glu;
        uint32_t copies = (uint32_t)(vyk.pool / record);
        if (copies > 64) copies = 64;
        q36_gpu_tensor *weights = copies ? q36_vk_tensor_alloc_kind_unlocked(copies * record, true, false) : NULL;
        q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * blocks * 36, true, true), *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * 65536, false, true);
        float *want = malloc(2 * TOKENS * rows * sizeof *want);
        if (!weights || !in || !out || !want) return false;
        weights->weight_only = true;
        for (uint64_t i = 0; i < copies * record; i++) weights->data[i] = (uint8_t)(int8_t)((int)(vyk_random() % 255) - 127);
        for (uint64_t b = 0; b < copies * record / 34; b++) {
            const uint16_t scale = (uint16_t)(0x0800 + vyk_random() % 0x0c00);
            memcpy(weights->data + (shape->packed ? b / 8 * 272 + 256 + 2 * (b % 8) : b * 34), &scale, 2);
        }
        for (unsigned k = 0; k < TOKENS; k++) for (unsigned b = 0; b < blocks; b++) {
            uint32_t *q = (uint32_t *)in->data + 9 * (k * blocks + b);
            q[0] = 0x1800 + vyk_random() % 0x0c00;
            for (unsigned i = 0; i < 32; i++) ((int8_t *)(q + 1))[i] = k == 1 ? (b % 2 ? 127 : -127) : (int8_t)((int)(vyk_random() % 255) - 127);
        }
        const uint32_t check = (vyk.runs - 1) % 8, last = (vyk.runs - 1) % copies;
        for (unsigned fresh = 0; fresh < 2; fresh++) for (unsigned i = 0; i < TOKENS; i++) for (unsigned row = 0; row < rows; row++) {
            const uint32_t *x = (uint32_t *)in->data + 9 * blocks * i;
            float v = vyk_q8_row(shape, weights->data + last * record, row, x, fresh);
            if (shape->glu) v = vyk_silu(v) * vyk_q8_row(shape, weights->data + last * record + half, row, x, fresh);
            want[(fresh * TOKENS + i) * rows + row] = v;
        }
        for (unsigned n = 0; n < sizeof counts / sizeof *counts; n++) for (unsigned k = 0; k < sizeof kernels / sizeof *kernels; k++) {
            const uint32_t tokens = counts[n];
            const bool fresh = kernels[k].fresh;
            if (!(kernels[k].shapes >> s & 1) || (kernels[k].only && kernels[k].only != tokens)) continue;
            q36_vk_kernel kernel = Q36_VK_KERNEL(kernels[k].path, shape->glu ? 4 : 3, fresh ? 8 : 16, 4);
            kernel.tokens = fresh ? tokens : kernels[k].tokens, kernel.wave = fresh ? 64 : 0;
            const uint32_t old[4] = {blocks * 32, rows, blocks * 34, 16384}, new[2] = {blocks * 9, 16384};
            static struct vyk_run runs[VYK_RUNS];
            static q36_gpu_tensor from[VYK_RUNS], second[VYK_RUNS], to[VYK_RUNS];
            for (uint32_t i = 0; i < vyk.runs; i++) {
                from[i] = vyk_view(weights, i % copies * record, half);
                second[i] = vyk_view(weights, i % copies * record + record - half, half);
                to[i] = vyk_view(out, (uint64_t)(i % 8) * TOKENS * 65536, TOKENS * 65536);
                runs[i] = (struct vyk_run){&kernel, {&from[i], in, &to[i], &second[i]}, fresh ? (const void *)new : old, fresh ? sizeof new : sizeof old, {rows / kernels[k].group, kernels[k].each ? tokens : 1, 1}};
            }
            memset(out->data + (uint64_t)check * TOKENS * 65536, 0, TOKENS * 65536);
            const struct vyk_time t = vyk_time(runs, vyk.runs);
            struct vyk_match m = {0};
            for (unsigned i = 0; i < tokens; i++) {
                const struct vyk_match one = vyk_compare((float *)(out->data + (uint64_t)check * TOKENS * 65536) + 16384 * i, want + (fresh * TOKENS + i) * rows, rows);
                m.same += one.same, m.of += one.of;
                if (!(one.worst <= m.worst)) m.worst = one.worst;
            }
            const bool right = t.ok && m.same == m.of;
            printf("vyk matrix/Q8_0/%s rows=%u %s us=%.2f least=%.2f flow=%.2f MB=%.2f GB/s=%.0f same=%u/%u off=%.1e%s\n", shape->name, tokens, strrchr(kernels[k].path, 47) + 1,
                   t.middle, t.least, t.flow, record * 1e-6, record / t.middle * 1e-3, m.same, m.of, m.worst, right ? "" : " FAIL");
            if (!right) vyk.failed = true;
            q36_vk_kernel_destroy(&kernel);
        }
        free(want);
        q36_vk_tensor_free_unlocked(weights);
        q36_vk_tensor_free_unlocked(in);
        q36_vk_tensor_free_unlocked(out);
    }
    return true;
}

/* -------------------------------------------------------------- activations */

/* The quantizers in front of the experts: the present ones, and the one that
 * writes the values as pairs too. All must give the same block. */
static bool vyk_quant(void) {
    enum { TOKENS = 2, ROW = 16384 };
    static const struct { const char *name, *path; uint32_t key, wave, buffers, blocks, wide, type; } k[] = {
        {"quant/gate", "vulkan/quantize_q8_k.spv", 0, 0, 2, 8, 0, 0},
        {"quant/gate/IQ3_XXS", "vulkan/vy_quant.spv", 2 + 256 * 18, 64, 3, 8, 1024, 18},
        {"quant/gate/IQ3_S", "vulkan/vy_quant.spv", 2 + 256 * 21, 64, 3, 8, 1024, 21},
        {"quant/gate/IQ4_XS", "vulkan/vy_quant.spv", 2 + 256 * 23, 64, 3, 8, 1024, 23},
        {"quant/gate/Q4_K", "vulkan/vy_quant.spv", 2 + 256 * 12, 64, 3, 8, 1024, 12},
        {"quant/gate/Q6_K", "vulkan/vy_quant.spv", 2 + 256 * 14, 64, 3, 8, 1024, 14},
        {"quant/down", "vulkan/qwen4_hc_quant.spv", 1, 0, 3, 16, 0, 0},
        {"quant/down/IQ3_XXS", "vulkan/vy_quant.spv", 1 + 256 * 18, 64, 3, 16, 2048, 18},
        {"quant/down/IQ3_S", "vulkan/vy_quant.spv", 1 + 256 * 21, 64, 3, 16, 2048, 21},
        {"quant/down/IQ4_XS", "vulkan/vy_quant.spv", 1 + 256 * 23, 64, 3, 16, 2048, 23},
        {"quant/down/Q4_K", "vulkan/vy_quant.spv", 1 + 256 * 12, 64, 3, 16, 2048, 12},
    };
    if (vyk.only && !strstr("quant", vyk.only) && strncmp(vyk.only, "quant", 5)) return true;
    q36_gpu_tensor *in = q36_vk_tensor_alloc_kind_unlocked(TOKENS * ROW * 4, true, true), *up = q36_vk_tensor_alloc_kind_unlocked(TOKENS * ROW * 4, true, true);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(8ull * TOKENS * ROW * 4, false, true);
    uint32_t *want = calloc(TOKENS * ROW, 4);
    if (!in || !up || !out || !want) return false;
    /* Sums of uniform numbers, and one block of zeros. */
    for (uint32_t i = 0; i < TOKENS * ROW; i++) {
        float *x = (float *)in->data, *y = (float *)up->data;
        x[i] = y[i] = 0;
        for (int j = 0; j < 4; j++) x[i] += (float)vyk_random() * 0x1p-31f - 1, y[i] += (float)vyk_random() * 0x1p-32f - 0.5f;
        if (i % ROW / 256 == 3) x[i] = 0;
    }
    const uint32_t check = (vyk.runs - 1) % 8;
    for (unsigned i = 0; i < sizeof k / sizeof *k; i++) {
        q36_vk_kernel kernel = Q36_VK_KERNEL(k[i].path, k[i].buffers, 12, 2);
        kernel.tokens = k[i].key, kernel.wave = k[i].wave;
        const uint32_t tokens = k[i].path[7] == 'q' && k[i].blocks == 8 ? 1 : TOKENS; /* the old one has rows without gaps */
        const uint32_t push[3] = {256 * k[i].blocks, k[i].blocks, tokens};
        static struct vyk_run runs[VYK_RUNS];
        static q36_gpu_tensor to[VYK_RUNS];
        for (uint32_t r = 0; r < vyk.runs; r++) {
            to[r] = vyk_view(out, (uint64_t)(r % 8) * TOKENS * ROW * 4, TOKENS * ROW * 4);
            runs[r] = (struct vyk_run){&kernel, {in, &to[r], up}, push, sizeof push, {k[i].blocks, tokens, 1}};
        }
        memset(out->data, 0, out->bytes);
        const struct vyk_time t = vyk_time(runs, vyk.runs);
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
            vy_wide(k[i].type, (const int8_t *)(g + 2), wide);
            const unsigned words = k[i].type == 18 || k[i].type == 14 ? 144 : 136;
            for (unsigned j = 0; j < words; j++) pairs += got[row * ROW + k[i].wide + b * 144 + j] == wide[j], pairs_of++;
        }
        const bool right = t.ok && same == of && pairs == pairs_of;
        printf("vyk %s rows=%u %s wave=%u us=%.2f least=%.2f flow=%.2f same=%u/%u pairs=%u/%u%s\n", k[i].name, tokens, strrchr(k[i].path, '/') + 1,
               k[i].wave, t.middle, t.least, t.flow, same, of, pairs, pairs_of, right ? "" : " FAIL");
        if (!right) vyk.failed = true;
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
static struct vyk_time vyk_chain(const struct vyk_run *run, uint32_t steps) {
    static struct vyk_run all[VYK_RUNS];
    static double at[VYK_RUNS][2], took[VYK_RUNS];
    uint32_t times = vyk.runs == 1 ? 1 : VYK_RUNS / steps;
    for (uint32_t i = 0; i < times * steps; i++) all[i] = run[i % steps];
    struct vyk_time t = {.ok = vyk_record(all, times * steps, false, at)};
    if (vyk.runs > 1) t.ok = t.ok && vyk_record(all, times * steps, false, at); /* the first one compiles */
    if (!t.ok) return t;
    for (uint32_t i = 0; i < times; i++) took[i] = (at[(i + 1) * steps - 1][1] - at[i * steps][0]) * 1e-3;
    qsort(took, times, sizeof *took, vyk_by_value);
    t.middle = took[times / 2], t.least = took[0];
    return t;
}

static void vyk_say(const char *name, const char *path, uint32_t rows, struct vyk_time t, uint32_t same, uint32_t of, double off) {
    const bool right = t.ok && same == of;
    printf("vyk %s rows=%u %s us=%.2f least=%.2f same=%u/%u off=%.1e%s\n", name, rows, path, t.middle, t.least, same, of, off, right ? "" : " FAIL");
    if (!right) vyk.failed = true;
}

/* One hyper-connection of Qwen4: 4 x 2048 numbers in, normalized, down to 260
 * and up again, mixed to 2048. Today five kernels, then the three new ones. */
static bool vyk_hc(void) {
    enum { TOKENS = 8, ROW = 16384, DOWN = 260, DOWN_BYTES = 8704, UP_BYTES = 272 };
    if (vyk.only && strncmp(vyk.only, "hc", 2)) return true;
    q36_gpu_tensor *down = q36_vk_tensor_alloc_kind_unlocked(DOWN * DOWN_BYTES, true, true), *up = q36_vk_tensor_alloc_kind_unlocked(8192 * UP_BYTES, true, true);
    q36_gpu_tensor *weight = q36_vk_tensor_alloc_kind_unlocked(8192 * 4, true, true), *t[10];
    /* In, normalized, bytes, low, bytes, gates, out: old ones, then new ones */
    enum { IN, XN, Q, LOW, LOWQ, GATES, OUT, XN2, LOW2, OUT2 };
    bool ok = down && up && weight;
    for (unsigned i = 0; i < 10; i++) ok = (t[i] = q36_vk_tensor_alloc_kind_unlocked(TOKENS * ROW * 4, true, true)) != NULL && ok;
    if (!ok) return false;
    for (unsigned i = 0; i < DOWN * DOWN_BYTES; i++) down->data[i] = (uint8_t)((int)(vyk_random() % 255) - 127);
    for (unsigned i = 0; i < 8192 * UP_BYTES; i++) up->data[i] = (uint8_t)((int)(vyk_random() % 255) - 127);
    for (unsigned i = 0; i < DOWN * 256; i++) { const uint16_t d = (uint16_t)(0x0800 + vyk_random() % 0x0800); memcpy(down->data + 34 * i, &d, 2); }
    /* The up matrix is packed: of eight rows and 32 columns first the bytes, then eight scales. */
    for (unsigned i = 0; i < 1024 * 8; i++) for (unsigned j = 0; j < 8; j++) {
        const uint16_t d = (uint16_t)(0x0c00 + vyk_random() % 0x0c00);
        memcpy(up->data + 272 * i + 256 + 2 * j, &d, 2);
    }
    float *in = (float *)t[IN]->data;
    for (unsigned i = 0; i < 8192; i++) ((float *)weight->data)[i] = 0.5f + (float)vyk_random() * 0x1p-32f;
    for (unsigned i = 0; i < TOKENS * ROW; i++) {
        const unsigned block = i % ROW / 32;
        in[i] = 0;
        for (int j = 0; j < 4; j++) in[i] += (float)vyk_random() * 0x1p-31f - 1;
        if (block == 5) in[i] = 0;
        if (block == 70) in[i] *= 1e-25f;
        if (block == 71 && i % 32 == 9) in[i] = 3e4f;
    }
    for (unsigned i = 0; i < 10; i++) if (i != IN) memset(t[i]->data, 0, t[i]->bytes);
    q36_vk_kernel k[] = {
        Q36_VK_KERNEL("vulkan/qwen4_norm64.spv", 6, 32, 1), Q36_VK_KERNEL("vulkan/qwen4_ops_fma.spv", 6, 32, 1),
        Q36_VK_KERNEL("vulkan/qwen4_q8_decode256.spv", 3, 16, 4), Q36_VK_KERNEL("vulkan/qwen4_hc_q8_quant.spv", 3, 12, 6),
        Q36_VK_KERNEL("vulkan/qwen4_hc_q8_up.spv", 5, 16, 4), Q36_VK_KERNEL("vulkan/vy_hc_in.spv", 4, 8, 12),
        Q36_VK_KERNEL("vulkan/vy_hc_out.spv", 5, 4, 20), Q36_VK_KERNEL("vulkan/vy_q8_down.spv", 3, 20, 4),
        Q36_VK_KERNEL("vulkan/vy_q8_down.spv", 3, 20, 4), Q36_VK_KERNEL("vulkan/vy_q8_down.spv", 3, 20, 4),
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
    struct vyk_time all = {0};
    for (unsigned n = 0; ok && n < TOKENS; n++) {
        for (unsigned i = 0; i < 10; i++) row[n][i] = vyk_view(t[i], (uint64_t)n * (i == Q ? 9216 : ROW * 4), i == Q ? 9216 : ROW * 4);
        q36_gpu_tensor *v = row[n];
        const struct vyk_run old[5] = {
            {&k[NORM], {&v[XN], &v[IN], weight, &v[XN], &v[XN], &v[XN]}, norm, 32, {4, 1, 1}},
            {&k[QUANT], {&v[Q], &v[XN], &v[Q], &v[Q], &v[Q], &v[Q]}, quant, 32, {32, 1, 1}},
            {&k[OLD_DOWN], {down, &v[Q], &v[LOW]}, old_down, 16, {DOWN, 1, 1}},
            {&k[LOW_QUANT], {&v[LOW], &v[LOWQ], &v[GATES]}, low_quant, 12, {1, 1, 1}},
            {&k[OLD_UP], {up, &v[LOWQ], &v[OUT], &v[XN], &v[LOWQ]}, old_up, 16, {256, 1, 1}},
        };
        all = vyk_chain(old, 5);
        if (n == 0) {
            vyk_say("hc/all", "five", 1, all, 0, 0, 0);
            static const char *names[5] = {"hc/norm", "hc/quant", "hc/down", "hc/low", "hc/up"};
            for (unsigned i = 0; i < 5 && vyk.runs > 1; i++) vyk_say(names[i], strrchr(old[i].kernel->path, '/') + 1, 1, vyk_chain(&old[i], 1), 0, 0, 0);
        }
        /* Numbers the fast ways cannot do, for the last two kernels. */
        if (n % 2) {
            static const float odd[8] = {0, -0.0f, 1e-20f, -1e-20f, 380, -380, 1e5f, -1e5f};
            for (unsigned i = 0; i < 8; i++) ((float *)v[LOW].owner->data)[n * ROW + 9 * i + 32 * (n / 2)] = odd[i];
            ((float *)v[LOW].owner->data)[n * ROW + 257] = 1e5f, ((float *)v[LOW].owner->data)[n * ROW + 258] = -420;
            ok = vyk_chain(&old[3], 2).ok;
        }
        ok = ok && all.ok;
    }
    if (!ok) { printf("FAIL hc: the present kernels\n"); return false; }

    /* Norm and bytes. */
    q36_gpu_tensor bytes = vyk_view(t[OUT2], 0, t[OUT2]->bytes);
    struct vyk_run run = {&k[NEW_IN], {t[IN], weight, t[XN2], &bytes}, new_in, 8, {4, TOKENS, 1}}, one = run;
    one.groups[1] = 1;
    struct vyk_time time = vyk_chain(&one, 1), eight = vyk_chain(&run, 1);
    uint32_t same = 0, of = 0;
    for (unsigned n = 0; n < TOKENS; n++) for (unsigned i = 0; i < 8192; i++) same += !memcmp(t[XN2]->data + 4 * (n * ROW + i), t[XN]->data + 4 * (n * ROW + i), 4), of++;
    for (unsigned i = 0; i < TOKENS * 2304; i++) same += ((uint32_t *)t[OUT2]->data)[i] == ((uint32_t *)t[Q]->data)[i], of++;
    vyk_say("hc/in", "vy_hc_in.spv", 1, time, same, of, 0);
    vyk_say("hc/in", "vy_hc_in.spv", TOKENS, eight, same, of, 0);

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
        time = vyk_chain(&(struct vyk_run){&k[i], {down, t[Q], t[LOW2]}, new_down, 20, {DOWN, 1, 1}}, 1);
        struct vyk_match m = {0};
        for (uint32_t n = 0; n < rows; n++) {
            const struct vyk_match a = vyk_compare((float *)t[LOW2]->data + n * ROW, want + n * DOWN, DOWN);
            /* Even rows of the present kernel's result still are what it gave. */
            const struct vyk_match b = vyk_compare((float *)t[LOW2]->data + n * ROW, (float *)t[LOW]->data + n * ROW, DOWN);
            m.same += a.same, m.of += a.of;
            if (n % 2 == 0 && !(b.worst <= m.worst)) m.worst = b.worst;
        }
        if (!(m.worst < 1e-4)) time.ok = false;
        vyk_say("hc/down", "vy_q8_down.spv", rows, time, m.same, m.of, m.worst);
    }
    free(want);

    /* Quantize, up and mix. */
    memset(t[XN2]->data, 0, t[XN2]->bytes);
    run = (struct vyk_run){&k[NEW_OUT], {up, t[LOW], t[OUT2], t[XN], t[XN2]}, inject, 4, {128, TOKENS, 1}}, one = run;
    one.groups[1] = 1;
    time = vyk_chain(&one, 1), eight = vyk_chain(&run, 1);
    same = of = 0;
    for (unsigned n = 0; n < TOKENS; n++) {
        for (unsigned i = 0; i < 2048; i++) same += !memcmp(t[OUT2]->data + 4 * (n * ROW + i), t[OUT]->data + 4 * (n * ROW + i), 4), of++;
        for (unsigned i = 0; i < 4; i++) same += !memcmp(t[XN2]->data + 4 * (n * ROW + i), t[GATES]->data + 4 * (n * ROW + i), 4), of++;
    }
    vyk_say("hc/out", "vy_hc_out.spv", 1, time, same, of, 0);
    vyk_say("hc/out", "vy_hc_out.spv", TOKENS, eight, same, of, 0);

    /* All of it. */
    for (unsigned n = 1; n <= 8; n *= n == 2 ? 4 : 2) {
        const struct vyk_run new[3] = {
            {&k[NEW_IN], {t[IN], weight, t[XN2], t[Q]}, new_in, 8, {4, n, 1}},
            {&k[n == 1 ? NEW_DOWN : n == 2 ? NEW_DOWN2 : NEW_DOWN8], {down, t[Q], t[LOW2]}, new_down, 20, {DOWN, 1, 1}},
            {&k[NEW_OUT], {up, t[LOW2], t[OUT2], t[XN2], t[GATES]}, inject, 4, {128, n, 1}},
        };
        if (vyk.runs > 1) vyk_say("hc/all", "three", n, vyk_chain(new, 3), 0, 0, 0);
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
static bool vyk_reads(void) {
    if (!vyk.only || strcmp(vyk.only, "read")) return true;
    static const uint32_t kib[] = {128, 512, 1024, 3072, 12288, 49152}, at_once[] = {1, 4, 8}, steps[] = {1, 2, 4, 8};
    q36_gpu_tensor *from = q36_vk_tensor_alloc_kind_unlocked(vyk.pool + 65536, true, false), *out = q36_vk_tensor_alloc_kind_unlocked(8 << 20, false, true);
    if (!from || !out) return false;
    from->weight_only = true;
    for (uint64_t i = 0; i < from->bytes / 4; i++) ((uint32_t *)from->data)[i] = vyk_random();
    for (unsigned a = 0; a < 3; a++) for (unsigned s = 0; s < 4; s++) {
        q36_vk_kernel kernel = Q36_VK_KERNEL("vulkan/vy_read.spv", 2, 8, 1);
        kernel.tokens = at_once[a] + 256 * steps[s];
        for (unsigned z = 0; z < sizeof kib / sizeof *kib; z++) {
            const uint32_t each = 1024 * at_once[a] * steps[s], groups = kib[z] * 1024 / each;
            const uint64_t bytes = (uint64_t)groups * each;
            if (!groups || groups > 65535 || bytes * vyk.runs > 64 * vyk.pool) continue;
            static struct vyk_run runs[VYK_RUNS];
            static q36_gpu_tensor to[VYK_RUNS];
            static uint32_t push[VYK_RUNS][2];
            for (uint32_t r = 0; r < vyk.runs; r++) {
                to[r] = vyk_view(out, (uint64_t)(r % 8) << 20, 1 << 20);
                push[r][0] = (uint32_t)((bytes * r % (vyk.pool - bytes)) / 256 * 16);
                runs[r] = (struct vyk_run){&kernel, {from, &to[r]}, push[r], 8, {groups, 1, 1}};
            }
            const struct vyk_time t = vyk_time(runs, vyk.runs);
            printf("vyk read/%u waves=%u lines=%u steps=%u us=%.2f least=%.2f flow=%.2f GB/s=%.0f flow=%.0f%s\n", kib[z], groups, 8 * at_once[a], steps[s],
                   t.middle, t.least, t.flow, bytes / t.middle * 1e-3, bytes / t.flow * 1e-3, t.ok ? "" : " FAIL");
            if (!t.ok) vyk.failed = true;
        }
        q36_vk_kernel_destroy(&kernel);
    }
    q36_vk_tensor_free_unlocked(from);
    q36_vk_tensor_free_unlocked(out);
    return true;
}

/* Does the GPU's second cache keep what a dispatch read until the next one? And what
 * does a barrier cost? The same memory is read three times, after 12 MB of other. */
static bool vyk_cache(void) {
    enum { TIMES = 8, SMALL = 64 };
    if (!vyk.only || strcmp(vyk.only, "cache")) return true;
    static const uint32_t kib[] = {64, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192};
    static const char *const names[] = {"nothing", "engine", "wait", "read"};
    q36_gpu_tensor *from = q36_vk_tensor_alloc_kind_unlocked(vyk.pool + 65536, true, false), *out = q36_vk_tensor_alloc_kind_unlocked(8 << 20, false, true);
    if (!from || !out) return false;
    from->weight_only = true;
    for (uint64_t i = 0; i < from->bytes / 4; i++) ((uint32_t *)from->data)[i] = vyk_random();
    q36_vk_kernel kernel = Q36_VK_KERNEL("vulkan/vy_read.spv", 2, 8, 1);
    kernel.tokens = 4 + 256;
    static struct vyk_run runs[VYK_RUNS];
    static q36_gpu_tensor to[VYK_RUNS];
    static uint32_t push[VYK_RUNS][2];
    static uint8_t before[VYK_RUNS];
    static double at[VYK_RUNS][2];
    for (uint32_t r = 0; r < VYK_RUNS; r++) to[r] = vyk_view(out, (uint64_t)(r % 64) << 17, 1 << 17);
    bool ok = true;
    for (unsigned kind = VYK_ENGINE; kind <= VYK_READ; kind++) for (unsigned z = 0; z < sizeof kib / sizeof *kib; z++) {
        double took[3][TIMES];
        for (uint32_t r = 0; r < 4 * TIMES; r++) {
            const uint32_t bytes = r % 4 ? kib[z] * 1024 : 12 << 20;
            const uint64_t place = r % 4 ? (r / 4 * 2 + 1) * (12ull << 20) % (vyk.pool - (12 << 20)) : r / 4 * (24ull << 20) % (vyk.pool - (12 << 20));
            push[r][0] = (uint32_t)(place / 16);
            before[r] = r % 4 < 2 ? VYK_ENGINE : r % 4 == 2 ? kind : VYK_ENGINE;
            runs[r] = (struct vyk_run){&kernel, {from, &to[r]}, push[r], 8, {bytes / 4096, 1, 1}};
        }
        vyk_before = before;
        ok = ok && vyk_record(runs, 4 * TIMES, true, at);
        vyk_before = NULL;
        for (uint32_t r = 0; r < 4 * TIMES; r++) if (r % 4) took[r % 4 - 1][r / 4] = (at[r][1] - at[r][0]) * 1e-3;
        for (unsigned i = 0; i < 3; i++) qsort(took[i], TIMES, sizeof(double), vyk_by_value);
        printf("vyk cache/%u first=%.2f after_%s=%.2f after_engine=%.2f us\n", kib[z], took[0][TIMES / 2], names[kind], took[1][TIMES / 2], took[2][TIMES / 2]);
    }
    for (unsigned kind = VYK_NOTHING; kind <= VYK_READ; kind++) {
        for (uint32_t r = 0; r < SMALL; r++) {
            push[r][0] = r * 256, before[r] = kind;
            runs[r] = (struct vyk_run){&kernel, {from, &to[r]}, push[r], 8, {1, 1, 1}};
        }
        vyk_before = before;
        ok = ok && vyk_record(runs, SMALL, true, at) && vyk_record(runs, SMALL, true, at);
        vyk_before = NULL;
        double took[SMALL];
        for (uint32_t r = 0; r < SMALL; r++) took[r] = (at[r][1] - at[r][0]) * 1e-3;
        qsort(took, SMALL, sizeof *took, vyk_by_value);
        printf("vyk barrier/%s from_one_to_the_next=%.2f length=%.2f us\n", names[kind], (at[SMALL - 1][0] - at[0][0]) * 1e-3 / (SMALL - 1), took[SMALL / 2]);
    }
    if (!ok) vyk.failed = true;
    q36_vk_kernel_destroy(&kernel);
    q36_vk_tensor_free_unlocked(from);
    q36_vk_tensor_free_unlocked(out);
    return true;
}

/* ---------------------------------------------------------- attention of Muse */

/* Times one call that records several dispatches: from the first one's begin to the last one's end. */
static bool vyk_calls(bool (*call)(const void *), const void *with, uint32_t count, double *middle) {
    static uint64_t ticks[Q36_VK_PROF_QUERY_CAP][2];
    static double took[VYK_RUNS];
    uint32_t begin[VYK_RUNS + 1];
    pthread_mutex_lock(&q36_vk_mu);
    bool ok = q36_vk_flush_unlocked();
    for (uint32_t i = 0; ok && i < count; i++) {
        begin[i] = q36_vk_prof_query_count;
        q36_vk_hazard_all = true;
        pthread_mutex_unlock(&q36_vk_mu);
        ok = call(with);
        pthread_mutex_lock(&q36_vk_mu);
        if (q36_vk_prof_query_count <= begin[i]) ok = false;
    }
    begin[count] = q36_vk_prof_query_count;
    const uint32_t all = begin[count];
    ok = q36_vk_flush_unlocked() && ok;
    ok = ok && vkGetQueryPoolResults(q36_vk.device, q36_vk.query_pool, 0, all, sizeof ticks[0] * all, ticks, sizeof ticks[0],
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS;
    for (uint32_t i = 0; ok && i < count; i++) {
        uint64_t last = 0;
        for (uint32_t t = begin[i]; t < begin[i + 1]; t++) if (ticks[t][0] > last) last = ticks[t][0];
        took[i] = (double)(last - ticks[begin[i]][0]) * q36_vk.props.limits.timestampPeriod * 1e-3;
    }
    pthread_mutex_unlock(&q36_vk_mu);
    if (ok) qsort(took, count, sizeof *took, vyk_by_value), *middle = took[count / 2];
    return ok;
}

struct vyk_muse { q36_gpu_tensor *out, *parts, *q, *k, *v, *gate; uint32_t keys, pos, n, ring; bool old, blocks; };

static bool vyk_muse_call(const void *with) {
    const struct vyk_muse *m = with;
    if (!m->old) return q36_gpu_vy_muse_attention(m->out, m->parts, m->q, m->k, m->v, m->gate, m->keys, m->pos, m->n, m->ring);
    /* As muse_gpu_attention does it. */
    const uint32_t end = m->pos + m->n, keys = m->ring && end > VY_MUSE_WINDOW ? VY_MUSE_WINDOW : end;
    const uint32_t limit = (uint32_t)(m->parts->bytes / ((uint64_t)m->n * VY_MUSE_SUMS)), span = ((keys + limit - 1) / limit + 511) & ~511u, spans = (keys + span - 1) / span;
    uint32_t p[8] = {1, m->pos, m->ring, m->keys, 2, spans, span, !m->blocks};
    if (!q36_gpu_muse_op(spans > 1 ? m->parts : m->out, m->q, m->k, m->v, m->gate, p, VY_MUSE_HEADS, m->n, spans)) return false;
    p[0] = 2;
    return spans == 1 || q36_gpu_muse_op(m->out, m->parts, NULL, NULL, m->gate, p, VY_MUSE_HEADS, m->n, 1);
}

/* The rows of a cache: aligned ones, and for the first of them the same numbers in blocks. */
static void vyk_muse_rows(uint8_t *to, uint8_t *blocks, uint64_t rows, uint64_t some, bool q4, float scale) {
    const uint32_t body = q4 ? 16 : 32;
    for (uint64_t r = 0; r < rows; r++) {
        uint8_t row[272];
        for (unsigned i = 0; i < 8; i++) {
            const uint16_t d = q36_quant_f32_to_f16(scale * (0.75f + (float)(vyk_random() & 255) / 512));
            memcpy(row + 2 * i, &d, 2);
        }
        for (unsigned i = 0; i < 2 * body; i++) {
            const uint32_t bits = vyk_random();
            memcpy(row + 16 + 4 * i, &bits, 4);
        }
        memcpy(to + r * (16 + 8 * body), row, 16 + 8 * body);
        if (r < some) for (unsigned i = 0; i < 8; i++) {
            uint8_t *b = blocks + (r * 8 + i) * (2 + body);
            memcpy(b, row + 2 * i, 2);
            for (unsigned c = 0; c < body; c++) b[2 + c] = row[16 + i * body + (q4 ? c : 4 * (c % 8) + c / 8)];
        }
    }
}

/* The scale of 32 numbers in four bits as kv_store_quant.comp finds it, in 64-bit arithmetic. */
static float vyk_half(float f) { return q36_quant_f16_to_f32(q36_quant_f32_to_f16(f)); }
static int vyk_code(float d, float v) {
    const int q = (int)(v * (d != 0 ? (float)(1.0 / d) : 0) + 8.5f);
    return (q < 0 ? 0 : q > 15 ? 15 : q) - 8;
}
static float vyk_fit(float d, const float *v, double *error) {
    double up = 0, off = 0;
    int down = 0;
    for (unsigned i = 0; i < 32; i++) {
        const int q = vyk_code(d, v[i]);
        const double e = v[i] - (double)vyk_half(d) * q;
        up += (double)v[i] * q, down += q * q, off += e * e;
    }
    *error = (float)off;
    return down ? (float)(up / down) : d;
}
static float vyk_scale(const float *v) {
    float most = 0;
    for (unsigned i = 0; i < 32; i++) if (fabsf(v[i]) > fabsf(most)) most = v[i];
    const float start = most / -8;
    double error, e;
    float best = start + (vyk_fit(start, v, &e) - start) * 0.25f;
    vyk_fit(best, v, &error);
    for (unsigned sign = 0; sign < 2; sign++) {
        float d = sign ? (float)(-(double)start * 8 / 7) : start;
        for (unsigned pass = 0; pass < 2; pass++) {
            d = vyk_half(vyk_fit(vyk_half(d), v, &e));
            vyk_fit(d, v, &e);
            if (e < error) error = e, best = d;
        }
    }
    return best;
}

struct vyk_store { q36_gpu_tensor *t[4]; uint32_t type, row, n; bool old; };
static bool vyk_store_call(const void *with) {
    const struct vyk_store *s = with;
    return s->old ? q36_gpu_muse_kv_store(s->t[0], s->t[1], s->t[2], s->t[3], s->row, s->n, 16, 256, s->type, 2, true)
                  : q36_gpu_vy_muse_store(s->t[0], s->t[1], s->t[2], s->t[3], s->type, s->row, s->n);
}

/* The store of VEYRA_MUSE_STORE: how many blocks have exactly the scale and the codes that 64-bit arithmetic gives, and
 * the squared error of its rows over that of the exact ones. */
static bool vyk_stores(uint32_t times) {
    enum { ROWS = 8, FROM = 3, SIZE = ROWS * 256 };
    static float in[2][SIZE];
    static uint8_t rows[2][16 * 272], one[2][16 * 272];
    struct vyk_store s = {.row = FROM, .n = ROWS};
    bool ok = true;
    for (unsigned i = 0; i < 4; i++) ok = (s.t[i] = q36_gpu_tensor_alloc_uninitialized(i < 2 ? 16 * 272 : SIZE * 4)) != NULL && ok;
    setenv("VEYRA_MUSE_STORE", "1", 1);
    for (uint32_t q4 = 0; ok && q4 < 2; q4++) {
        uint32_t same[2] = {0};
        double off[2][2] = {{0}}, took[3] = {0};
        for (uint32_t i = 0; i < 2 * SIZE; i++) {   /* near a normal distribution; one block of zeros */
            float v = 0;
            for (unsigned j = 0; j < 6; j++) v += (float)(vyk_random() & 0xffff) / 65536 - 0.5f;
            in[i / SIZE][i % SIZE] = i % SIZE / 32 == 5 ? 0 : v * (i % 7 ? 1 : 3);
        }
        s.type = 1 + q4, s.old = false, s.n = ROWS;
        for (unsigned i = 0; ok && i < 2; i++) ok = q36_gpu_tensor_write(s.t[2 + i], 0, in[i], SIZE * 4);
        ok = ok && vyk_store_call(&s) && vyk_calls(vyk_store_call, &s, times, &took[1]);
        for (unsigned i = 0; ok && i < 2; i++) ok = q36_gpu_tensor_read(s.t[i], 0, rows[i], 16 * 272);
        struct vyk_store a = s;
        bool alone = true;
        a.n = 1;
        for (uint32_t r = 0; ok && r < ROWS; r++) {
            q36_gpu_tensor k = vyk_view(s.t[2], r * 1024, 1024), v = vyk_view(s.t[3], r * 1024, 1024);
            a.t[2] = &k, a.t[3] = &v, a.row = FROM + r;
            ok = vyk_store_call(&a) && (r || vyk_calls(vyk_store_call, &a, times, &took[0]));
        }
        for (unsigned i = 0; ok && i < 2; i++) {
            const uint32_t bytes = i || q4 ? 144 : 272, body = (bytes - 16) / 8;
            ok = q36_gpu_tensor_read(s.t[i], 0, one[i], 16 * 272);
            alone = alone && !memcmp(one[i] + FROM * bytes, rows[i] + FROM * bytes, ROWS * bytes);
            for (uint32_t b = 0; b < ROWS * 8; b++) {
                const uint8_t *row = rows[i] + (FROM + b / 8) * bytes, *codes = row + 16 + b % 8 / 2 * 2 * body + b % 2 * body;
                const float *v = in[i] + b * 32;
                uint16_t have, want;
                memcpy(&have, row + b % 8 * 2, 2);
                float d = body == 16 ? vyk_scale(v) : 0, most = 0;
                double xx = 0, xq = 0;
                int code[32];
                for (unsigned j = 0; j < 32; j++) most = fmaxf(most, fabsf(v[j]));
                if (body == 32) d = (float)((double)most / 127);
                for (unsigned j = 0; j < 32; j++) {
                    code[j] = body == 16 ? vyk_code(d, v[j]) : (int)lrintf(v[j] * (d != 0 ? (float)(1.0 / d) : 0));
                    xx += (double)v[j] * v[j], xq += (double)v[j] * code[j];
                }
                if (body == 16 && !most) d = -0.0f;
                want = q36_quant_f32_to_f16(i && xq != 0 ? (float)(xx / xq) : d);
                bool right = have == want;
                for (unsigned j = 0; j < 32; j++) {
                    const int got = body == 16 ? (codes[j % 16] >> (j < 16 ? 0 : 4) & 15) - 8 : (int8_t)codes[4 * (j % 8) + j / 8];
                    const double x = v[j] - (double)q36_quant_f16_to_f32(have) * got, y = v[j] - (double)q36_quant_f16_to_f32(want) * code[j];
                    right = right && got == code[j], off[i][0] += x * x, off[i][1] += y * y;
                }
                same[i] += right;
            }
        }
        if (ok && times > 1) s.old = true, s.n = 1, ok = vyk_calls(vyk_store_call, &s, times, &took[2]);   /* needs 64-bit floats */
        const double keys = off[0][0] / off[0][1], values = off[1][0] / off[1][1];
        if (!alone || !(keys < 1.001) || !(values < 1.001)) vyk.failed = true;
        printf("vyk muse/store_%s us=%.1f of_8=%.1f before=%.1f bits=%s blocks_same=%u,%u of %u error=%.6f,%.6f\n", q4 ? "q4_0" : "q8_0", took[0], took[1], took[2],
               alone ? "as_alone" : "OTHER", same[0], same[1], ROWS * 8, keys, values);
    }
    for (unsigned i = 0; i < 4; i++) q36_gpu_tensor_free(s.t[i]);
    return ok;
}

/* The kernels of VEYRA_MUSE_ATTN against the ones they replace, over a cache of random numbers, which lies once in
 * the memory the engine takes for it and once in the kind the weights have. "off" is the difference between the
 * two; "bits" says whether each row of a batch has the bits it has by itself. */
static bool vyk_muse(void) {
    enum { MOST = 8, RING = VY_MUSE_WINDOW + 127, ROW = 128 * VY_MUSE_HEADS, KEYS, VALUES, QUERY, GATE, OUT, PARTS, BLOCK_KEYS, BLOCK_VALUES, TENSORS };
    if (!vyk.only || strcmp(vyk.only, "muse")) return true;
    setenv("VEYRA_MUSE_ATTN", "1", 1);
    if (!q36_gpu_vy_muse_attn()) { printf("vyk muse: needs 64 lanes and fp16\n"); return true; }
    static const uint32_t contexts[] = {300, 2100, 8192, 32768, 131072, 262144, 524288}, together[] = {1, 2, 3, 4, 8};
    const uint32_t times = vyk.runs == 1 ? 1 : 16;
    const uint64_t cap = vyk.pool / 416 < 524288 + MOST ? vyk.pool / 416 : 524288 + MOST, some = cap < 131072 + MOST ? cap : 131072 + MOST;
    const uint64_t sizes[] = {cap * 272, cap * 144, MOST * ROW * 4, MOST * ROW * 4, MOST * ROW * 4, 2048ull * VY_MUSE_SUMS, some * 272, some * 144};
    float *alone = malloc(MOST * ROW * 4), *got = malloc(MOST * ROW * 4);
    pthread_mutex_unlock(&q36_vk_mu);
    bool ok = vyk_stores(times) && alone && got;
    pthread_mutex_lock(&q36_vk_mu);
    for (unsigned local = 0; ok && local < 2; local++) {
        q36_gpu_tensor *t[TENSORS - KEYS] = {0};
#define T(name) t[name - KEYS]
        for (unsigned i = 0; i < TENSORS - KEYS; i++) ok = (t[i] = q36_vk_tensor_alloc_kind_unlocked(sizes[i], local && i < 2, false)) != NULL && ok;
        for (uint32_t i = 0; ok && i < MOST * ROW; i++) {
            ((float *)T(QUERY)->data)[i] = ((float)(vyk_random() & 0xffff) / 32768 - 1) * 1.7f;
            ((float *)T(GATE)->data)[i] = (float)(vyk_random() & 0xffff) / 32768 - 1;
        }
        pthread_mutex_unlock(&q36_vk_mu);
        for (unsigned q4 = 0; ok && q4 < 2; q4++) {
            vyk_muse_rows(T(KEYS)->data, T(BLOCK_KEYS)->data, cap, some, q4, q4 ? 0.2f : 0.012f);
            vyk_muse_rows(T(VALUES)->data, T(BLOCK_VALUES)->data, cap, some, true, 0.2f);
            for (unsigned c = 0; ok && c < 2 * sizeof contexts / sizeof *contexts; c++) {
                const uint32_t at = contexts[c / 2], ring = c % 2 ? RING : 0;
                if (at + MOST > cap || (ring && at != 2100)) continue;
                struct vyk_muse m = {T(OUT), T(PARTS), NULL, T(KEYS), T(VALUES), NULL, q4 ? 2 : 1, at, 1, ring, false, false};
                double single = 0, before = 0, off = 0, scale = 0;
                for (uint32_t r = 0; ok && r < MOST; r++) {
                    q36_gpu_tensor q = vyk_view(T(QUERY), (uint64_t)r * ROW * 4, ROW * 4), g = vyk_view(T(GATE), (uint64_t)r * ROW * 4, ROW * 4);
                    m.q = &q, m.gate = &g, m.pos = at + r;
                    ok = vyk_muse_call(&m) && q36_gpu_tensor_read(m.out, 0, alone + r * ROW, ROW * 4);
                }
                m.q = T(QUERY), m.gate = T(GATE), m.pos = at;
                /* The kernels of today know aligned rows only with q8_0 keys, only without a window, and only on the console. */
                struct vyk_muse old = m;
                old.old = true, old.blocks = q4 || ring || !q36_gpu_muse_aligned();
                if (old.blocks) old.k = T(BLOCK_KEYS), old.v = T(BLOCK_VALUES);
                if (ok && (!old.blocks || at + 1 <= some)) {
                    ok = vyk_muse_call(&old) && q36_gpu_tensor_read(old.out, 0, got, ROW * 4) && vyk_calls(vyk_muse_call, &old, times, &before);
                    for (uint32_t i = 0; i < ROW; i++) off += ((double)got[i] - alone[i]) * ((double)got[i] - alone[i]), scale += (double)got[i] * got[i];
                }
                char name[64];
                snprintf(name, sizeof name, "vyk muse/%s_%s_%s_%u", q4 ? "q4_0" : "q8_0", ring ? "window" : "global", local ? "local" : "cached", at);
                for (unsigned n = 0; ok && n < sizeof together / sizeof *together; n++) {
                    double took = 0;
                    m.n = together[n];
                    ok = vyk_muse_call(&m) && q36_gpu_tensor_read(m.out, 0, got, (uint64_t)m.n * ROW * 4) && vyk_calls(vyk_muse_call, &m, times, &took);
                    const bool same = ok && !memcmp(got, alone, (uint64_t)m.n * ROW * 4);
                    if (!same) vyk.failed = true;
                    if (m.n == 1) single = took;
                    printf("%s rows=%u us=%.1f a_row=%.2f bits=%s", name, m.n, took, took / m.n / (single > 0 ? single : 1), same ? "as_alone" : "OTHER");
                    if (m.n == 1 && scale > 0) {
                        off = sqrt(off / scale);
                        printf(" before=%.1f off=%.1e", before, off);
                        if (!(off < 2e-2)) vyk.failed = true;
                    }
                    printf("\n");
                }
                /* More waves at a time, or fewer partial sums to add? */
                m.n = 1;
                if (times > 1 && !ring && at >= 8192) for (uint32_t most = 72; ok && most <= 252; most += 36) {
                    double took = 0;
                    vy_muse_most = most;
                    ok = vyk_calls(vyk_muse_call, &m, times, &took);
                    printf("%s spans=%u us=%.1f\n", name, most, took);
                }
                vy_muse_most = VY_MUSE_SPANS;
            }
        }
        pthread_mutex_lock(&q36_vk_mu);
        for (unsigned i = 0; i < TENSORS - KEYS; i++) if (t[i]) q36_vk_tensor_free_unlocked(t[i]);
#undef T
    }
    if (!ok) vyk.failed = true, printf("vyk muse: FAIL\n");
    free(alone), free(got);
    return true;
}

/* ----------------------------------------------------------- matrices of Muse */

struct vyk_dense { const uint8_t *map; q36_gpu_tensor *out, *x; uint64_t bytes; uint32_t type, width, rows, n; const char *form; };

static bool vyk_dense_call(const void *with) {
    const struct vyk_dense *d = with;
    if (d->form) return setenv("VEYRA_MUSE_MM", d->form, 1) == 0 && q36_gpu_vy_dense(d->out, d->map, d->bytes, 0, d->type, d->width, d->rows, d->x, d->n);
    return (d->type < 16 ? q36_gpu_matmul_k_quant_q8_scaled_tensor : q36_gpu_matmul_iq_quant_q8_scaled_tensor)
        (d->out, d->map, d->bytes, 0, d->type, d->width, d->rows, d->x, d->n, 1);
}

/* Blocks of random bits with a sensible scale. In each 64 rows one has all bits set and one none, for the largest sums. */
static void vyk_dense_fill(uint8_t *to, uint32_t type, uint32_t bytes, uint32_t blocks, uint32_t rows) {
    for (uint64_t i = 0; i + 4 <= (uint64_t)bytes * blocks * rows; i += 4) {
        const uint32_t bits = vyk_random();
        memcpy(to + i, &bits, 4);
    }
    for (uint32_t r = 0; r < rows; r++) for (uint32_t b = 0; b < blocks; b++) {
        uint8_t *w = to + ((uint64_t)r * blocks + b) * bytes;
        if (r % 64 < 2) memset(w, r % 64 ? 0 : 255, bytes);
        const uint16_t d = q36_quant_f32_to_f16(0.001f * (1 + (float)(vyk_random() & 255) / 256)), least = q36_quant_f32_to_f16(0.0007f);
        if (type == 10) memcpy(w + 80, &d, 2), memcpy(w + 82, &least, 2);
        else if (type == 11) memcpy(w + 108, &d, 2);
        else if (type != 29) memcpy(w, &d, 2);
        else for (unsigned i = 0; i < 4; i++) w[49 + 2 * i] = (uint8_t)((w[49 + 2 * i] & 15) | (d >> 4 * i & 15) << 4);
    }
}

/* The kernel of VEYRA_MUSE_MM against the ones it replaces, over made-up blocks: "before" is the time of today's kernel
 * for so many rows, "here" and "ahead" that of the new one, which widens its input itself or finds it so, and "narrow"
 * that of the faster of the two if a wave has only one set of rows, where it would have four. "off" is the
 * greatest difference from today's kernel for one row, measured by the size of the results; "bits" says whether each
 * row has the bits it has by itself, in both forms. */
static bool vyk_dense(void) {
    enum { MOST = 8, WIDTH = 19968 };
    static const uint32_t shape[][2] = {{6656, 19968}, {19968, 6656}, {6656, 4096}, {4096, 6656}, {6656, 256}}, together[] = {1, 2, 3, 4, 8};
    static const char *const names[] = {[10] = "Q2_K", [11] = "Q3_K", [16] = "IQ2_XXS", [17] = "IQ2_XS", [18] = "IQ3_XXS", [19] = "IQ1_S", [21] = "IQ3_S", [22] = "IQ2_S", [29] = "IQ1_M"};
    if (!vyk.only || strncmp(vyk.only, "dense", 5)) return true;
    const uint32_t times = vyk.runs == 1 ? 1 : 16, stride = WIDTH / 256;
    uint8_t *map = malloc(110ull * stride * 6656);
    float *alone = malloc(MOST * WIDTH * 4), *got = malloc(MOST * WIDTH * 4), *old = malloc(MOST * WIDTH * 4);
    q36_gpu_tensor *out = q36_vk_tensor_alloc_kind_unlocked(MOST * WIDTH * 4, false, false), *x = q36_vk_tensor_alloc_kind_unlocked(MOST * stride * sizeof(q36_vk_block_q8_K), false, false);
    bool ok = map && alone && got && old && out && x;
    const bool dense = q36_gpu_dense_model, checked = q36_vk_micro_batch;
    q36_gpu_dense_model = true;
    pthread_mutex_unlock(&q36_vk_mu);
    for (unsigned t = 0; ok && t < VY_DENSE_TYPES; t++) for (unsigned s = 0; ok && s < sizeof shape / sizeof *shape; s++) {
        const uint32_t type = vy_dense_types[t].type, width = shape[s][0], rows = vyk.runs == 1 ? 256 : shape[s][1], blocks = width / 256;
        struct vyk_dense d = {map, out, x, (uint64_t)vy_dense_types[t].bytes * blocks * rows, type, width, rows, 1, NULL};
        /* One run is for a PC, which needs long for each: every width once. */
        if (d.bytes > vyk.pool || (vyk.runs == 1 && (s == 2 || s == 4)) || (vyk.only[5] == '_' && strcmp(vyk.only + 6, names[type]))) continue;
        vyk_dense_fill(map, type, vy_dense_types[t].bytes, blocks, rows);
        pthread_mutex_lock(&q36_vk_mu);
        ok = q36_vk_flush_unlocked();
        /* The weights of another type may have had this place and size. */
        q36_gpu_tensor *w = ok ? q36_vk_weight_get_unlocked(map, d.bytes) : NULL;
        uint64_t at = 0;
        q36_gpu_tensor *root = w ? q36_gpu_tensor_root(w, &at) : NULL;
        if (root) memcpy(root->data + at, map, d.bytes);
        pthread_mutex_unlock(&q36_vk_mu);
        ok = root != NULL;
        for (uint32_t r = 0; ok && r < MOST; r++) for (uint32_t b = 0; b < blocks; b++) {
            q36_vk_block_q8_K *q = (q36_vk_block_q8_K *)x->data + r * blocks + b;
            q->d = 0.01f * (1 + (float)(vyk_random() & 255) / 256);
            memset(q->bsums, 0, sizeof q->bsums);
            for (unsigned i = 0; i < 256; i++) {
                q->qs[i] = (int8_t)(r % 4 == 1 ? 127 : r % 4 == 2 ? -127 : (int)(vyk_random() % 255) - 127);
                q->bsums[i / 16] = (int16_t)(q->bsums[i / 16] + q->qs[i]);
            }
        }
        x->write_gen++;
        double worst = 0;
        for (uint32_t r = 0; ok && r < MOST; r++) {
            const uint64_t row = (uint64_t)blocks * sizeof(q36_vk_block_q8_K);
            q36_gpu_tensor one = vyk_view(x, r * row, row);
            d.x = &one, d.form = NULL;
            ok = vyk_dense_call(&d) && q36_gpu_tensor_read(out, 0, old + r * rows, rows * 4ull);
            d.form = "2";
            ok = ok && vyk_dense_call(&d) && q36_gpu_tensor_read(out, 0, alone + r * rows, rows * 4ull);
            const struct vyk_match m = vyk_compare(alone + r * rows, old + r * rows, rows);
            if (!(m.worst <= worst)) worst = m.worst;
        }
        d.x = x;
        for (unsigned i = 0; ok && i < sizeof together / sizeof *together; i++) {
            double took[5] = {0};
            bool same = true;
            d.n = together[i];
            q36_vk_micro_batch = d.n > 1;
            for (unsigned form = 0; ok && form < 5; form++) {
                if (!form && vyk.runs == 1 && d.n > 1) continue;   /* the PC needs gigabytes to build some of these, and its times say nothing */
                d.form = form ? form % 2 ? "2" : "3" : NULL, vy_dense_sets = form < 3;
                ok = vyk_dense_call(&d) && q36_gpu_tensor_read(out, 0, got, (uint64_t)d.n * rows * 4) && vyk_calls(vyk_dense_call, &d, times, &took[form]);
                if (form && form < 3 && memcmp(got, alone, (uint64_t)d.n * rows * 4)) same = false;
            }
            vy_dense_sets = true;
            if (!same || !(worst < 1e-4)) vyk.failed = true;
            printf("vyk dense_%s/%ux%u rows=%u before=%.1f here=%.1f ahead=%.1f narrow=%.1f bits=%s off=%.1e\n", names[type], width, rows, d.n, took[0], took[1], took[2], fmin(took[3], took[4]), same ? "as_alone" : "OTHER", worst);
        }
        q36_vk_micro_batch = checked;
    }
    if (!ok) vyk.failed = true, printf("vyk dense: FAIL\n");
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_dense_model = dense;
    if (out) q36_vk_tensor_free_unlocked(out);
    if (x) q36_vk_tensor_free_unlocked(x);
    free(map), free(alone), free(got), free(old);
    return true;
}

/* kernels [-n RUNS] [-mib POOL] [-only PART]: PART is part of a line's name.
 * One run only compares the results, which is all a PC can do. The parts "read"
 * and "cache" measure plain reads and barriers, and only run by their name, as
 * does "muse", the attention of Muse at up to 512K tokens (-mib 224 for all), and
 * "dense" or "dense_IQ3_S", its matrices of all types or of one. */
int q36_gpu_vy_kernels(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    vyk.runs = 32, vyk.seed = 1, vyk.pool = 192ull << 20;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-n")) vyk.runs = (uint32_t)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-mib")) vyk.pool = strtoull(argv[i + 1], NULL, 10) << 20;
        else if (!strcmp(argv[i], "-only")) vyk.only = argv[i + 1];
        else { printf("FAIL unknown option %s\n", argv[i]); return 2; }
    }
    if (vyk.runs != 1 && (vyk.runs < 8 || vyk.runs > VYK_RUNS)) { printf("FAIL 1 run, or 8 to %d\n", VYK_RUNS); return 2; }
    setenv("Q36_VK_PROF_KERNEL", "1", 1);
    if (!q36_gpu_init()) { printf("FAIL no GPU\n"); return 1; }
    pthread_mutex_lock(&q36_vk_mu);
    const bool ok = vyk_reads() && vyk_cache() && vyk_muse() && vyk_dense() && vyk_quant() && vyk_hc() && vyk_matrix() && vyk_matrix_q8() && vyk_experts();
    pthread_mutex_unlock(&q36_vk_mu);
    printf("kernels: %s\n", ok && !vyk.failed ? "all right" : "FAIL");
    return ok && !vyk.failed ? 0 : 1;
}
