/* See vy_pack.h. Most interleaved layouts are those of Quarkstar's q36_vulkan.c (MIT, licenses/quarkstar.txt); those of
 * IQ1_M, Q2_K, Q3_K and Q2_0 are our own.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vy_pack.h"
#include "vy_experts.h"
#include "vy_files.h"
#include "vy_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vy_uses.inc"

#ifndef O_BINARY
#define O_BINARY 0
#endif

enum { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q6_K = 14, IQ1_S = 19, IQ4_NL = 20, IQ4_XS = 23, IQ1_M = 29, BF16 = 30, Q2_0 = 42 };

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint32_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

static bool because(char why[VY_PACK_WHY], const char *form, ...) {
    va_list list;
    va_start(list, form);
    vsnprintf(why, VY_PACK_WHY, form, list);
    va_end(list);
    return false;
}

/* ------------------------------------------------------------- types */

/* Every type of weights a GGUF can have: a block's weights and bytes, and whether the engine reads it outside of experts
 * (Q4_0 as Q8_0). */
static const struct { uint32_t type; uint16_t weights, bytes; bool reads; const char *name; } known[] = {
    {F32, 1, 4, true, "F32"}, {F16, 1, 2, true, "F16"}, {BF16, 1, 2, true, "BF16"}, {Q4_0, 32, 18, true, "Q4_0"}, {3, 32, 20, false, "Q4_1"},
    {6, 32, 22, false, "Q5_0"}, {7, 32, 24, false, "Q5_1"}, {Q8_0, 32, 34, true, "Q8_0"}, {Q2_K, 256, 84, true, "Q2_K"}, {Q3_K, 256, 110, true, "Q3_K"},
    {Q4_K, 256, 144, true, "Q4_K"}, {13, 256, 176, true, "Q5_K"}, {Q6_K, 256, 210, true, "Q6_K"}, {16, 256, 66, true, "IQ2_XXS"}, {17, 256, 74, true, "IQ2_XS"},
    {18, 256, 98, true, "IQ3_XXS"}, {IQ1_S, 256, 50, true, "IQ1_S"}, {IQ4_NL, 32, 18, true, "IQ4_NL"}, {21, 256, 110, true, "IQ3_S"}, {22, 256, 82, true, "IQ2_S"},
    {IQ4_XS, 256, 136, true, "IQ4_XS"}, {IQ1_M, 256, 56, true, "IQ1_M"}, {34, 256, 54, false, "TQ1_0"}, {35, 256, 66, false, "TQ2_0"},
    {39, 32, 17, false, "MXFP4"}, {40, 64, 36, false, "NVFP4"}, {41, 128, 18, false, "Q1_0"}, {Q2_0, 64, 18, false, "Q2_0"}, {26, 1, 4, true, "I32"}};

static int known_as(uint32_t type) {
    int i = sizeof known / sizeof *known;
    while (i-- && known[i].type != type) ;
    return i;
}
static const char *type_name(uint32_t type) {
    static _Thread_local char other[16];
    const int i = known_as(type);
    if (i >= 0) return known[i].name;
    snprintf(other, sizeof other, "number %u", type);
    return other;
}
static bool reads(uint32_t type) { const int i = known_as(type); return i >= 0 && known[i].reads; }

/* Bytes of so many weights, 0 if the type is unknown or a block would be cut. */
static uint64_t type_bytes(uint32_t type, uint64_t weights) {
    const int i = known_as(type);
    return i < 0 || weights % known[i].weights ? 0 : weights / known[i].weights * known[i].bytes;
}

/* The type experts are stored in. IQ1_S becomes IQ1_M, which has the same grid and room for finer scales: every weight
 * stays the same number. Q4_0 and Q8_0 become Q6_K, which is a little less exact, but only for a draft layer: it proposes
 * tokens, and what does not hold is thrown away. */
static uint32_t stored_type(uint32_t type, bool draft) {
    return type == IQ1_S ? IQ1_M : (type == Q4_0 || type == Q8_0) && draft ? Q6_K : vy_expert_block(type) ? type : UINT32_MAX;
}

static float half_to_float(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16, e = h >> 10 & 31, m = h & 1023;
    uint32_t bits;
    float f;
    if (e == 31) bits = sign | 0x7f800000u | m << 13;
    else if (e) bits = sign | (e + 112) << 23 | m << 13;
    else { f = (float)m / 16777216.0f; return sign ? -f : f; }
    memcpy(&f, &bits, 4);
    return f;
}

static uint32_t float_to_half(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    const uint32_t sign = bits >> 16 & 0x8000u;
    const int e = (int)(bits >> 23 & 255) - 112;
    uint32_t m = bits & 0x7fffffu;
    if (e >= 31) return sign | 0x7bffu; /* the largest there is */
    if (e > 0) return sign | (((uint32_t)e << 23 | m) + 0x1000u) >> 13;
    if (e < -10) return sign;
    m |= 0x800000u;
    return sign | (m + (1u << (13 - e))) >> (14 - e);
}

/* The codes of a block of Q6_K, from 0 to 63, where they belong. */
static void q6_codes(uint8_t *to, const uint8_t code[256]) {
    for (int part = 0; part < 2; part++) for (int i = 0; i < 32; i++) {
        const uint8_t *c = code + 128 * part + i;
        to[64 * part + i] = (uint8_t)((c[0] & 15) | (c[64] & 15) << 4);
        to[64 * part + 32 + i] = (uint8_t)((c[32] & 15) | (c[96] & 15) << 4);
        to[128 + 32 * part + i] = (uint8_t)(c[0] >> 4 | c[32] >> 4 << 2 | c[64] >> 4 << 4 | c[96] >> 4 << 6);
    }
}

/* Eight blocks of Q4_0 as one of Q6_K: a weight d (q - 8) as D s (k (q - 8)), with a scale s for 16 weights and k from
 * 1 to 4, which the codes have room for. */
static void q4_0_to_q6(uint8_t *to, const uint8_t *from) {
    float d[8], most = 0;
    uint8_t code[256];
    for (int g = 0; g < 8; g++) {
        d[g] = half_to_float(rd16(from + 18 * g));
        if (d[g] > most || -d[g] > most) most = d[g] < 0 ? -d[g] : d[g];
    }
    const uint16_t half = (uint16_t)float_to_half(most / 508);
    const float unit = half_to_float(half);
    memset(to, 0, 210);
    memcpy(to + 208, &half, 2);
    for (int g = 0; g < 8; g++) {
        int best = 0, times = 1;
        float off = most * 2;
        for (int k = 1; unit > 0 && k <= 4; k++) {
            const float at = d[g] / (unit * (float)k);
            int s = (int)(at < 0 ? at - 0.5f : at + 0.5f);
            s = s > 127 ? 127 : s < -127 ? -127 : s;
            float now = unit * (float)k * (float)s - d[g];
            if (now < 0) now = -now;
            if (now < off) off = now, best = s, times = k;
        }
        to[192 + 2 * g] = to[193 + 2 * g] = (uint8_t)(int8_t)best;
        for (int i = 0; i < 32; i++) code[32 * g + i] = (uint8_t)(((from[18 * g + 2 + i % 16] >> (i < 16 ? 0 : 4) & 15) - 8) * times + 32);
    }
    q6_codes(to, code);
}

/* Eight blocks of Q8_0 as one of Q6_K, whose 16 scales are so large that the largest of 16 weights just fits. */
static void q8_0_to_q6(uint8_t *to, const uint8_t *from) {
    float d[8], step[16], most = 0;
    uint8_t code[256];
    for (int k = 0; k < 16; k++) {
        const int8_t *c = (const int8_t *)from + 34 * (k / 2) + 2 + 16 * (k % 2);
        int largest = 0;
        for (int i = 0; i < 16; i++) largest = c[i] > largest ? c[i] : -c[i] > largest ? -c[i] : largest;
        d[k / 2] = half_to_float(rd16(from + 34 * (k / 2)));
        step[k] = (d[k / 2] < 0 ? -d[k / 2] : d[k / 2]) * (float)largest / 31;
        if (step[k] > most) most = step[k];
    }
    const uint16_t half = (uint16_t)float_to_half(most / 126);
    const float unit = half_to_float(half);
    memset(to, 0, 210);
    memcpy(to + 208, &half, 2);
    for (int k = 0; k < 16; k++) {
        const int8_t *c = (const int8_t *)from + 34 * (k / 2) + 2 + 16 * (k % 2);
        int s = unit > 0 ? (int)(step[k] / unit) + 1 : 0;
        if (s > 127) s = 127;
        to[192 + k] = (uint8_t)s;
        for (int i = 0; i < 16; i++) {
            const float at = s ? d[k / 2] * (float)c[i] / (unit * (float)s) : 0;
            const int q = (int)(at < 0 ? at - 0.5f : at + 0.5f);
            code[16 * k + i] = (uint8_t)((q > 31 ? 31 : q < -32 ? -32 : q) + 32);
        }
    }
    q6_codes(to, code);
}

/* The same weights: IQ1_M has a scale for 16 of them, not 32, and a shift for 8. */
static void iq1_s_to_m(uint8_t *to, const uint8_t *from) {
    uint32_t scale[4] = {0};
    const uint32_t d = rd16(from);
    memcpy(to, from + 2, 32);
    for (int g = 0; g < 8; g++) {
        const uint32_t h = rd16(from + 34 + 2 * g), shift = h >> 15 << 3, s = h >> 12 & 7;
        for (int j = 0; j < 2; j++) to[32 + 2 * g + j] = (uint8_t)((h >> (6 * j) & 7) | shift | (h >> (6 * j + 3) & 7) << 4 | shift << 4);
        scale[g / 2] |= (s | s << 3) << (6 * (g % 2));
    }
    for (int i = 0; i < 4; i++) {
        const uint16_t word = (uint16_t)(scale[i] | (d >> (4 * i) & 15) << 12);
        memcpy(to + 48 + 2 * i, &word, 2);
    }
}

/* The same weights with bytes for the codes. */
static void q4_0_to_q8(uint8_t *to, const uint8_t *from, uint64_t blocks) {
    for (; blocks; blocks--, to += 34, from += 18) {
        memcpy(to, from, 2);
        for (int i = 0; i < 16; i++) to[2 + i] = (uint8_t)((from[2 + i] & 15) - 8), to[18 + i] = (uint8_t)((from[2 + i] >> 4) - 8);
    }
}

/* One block of 256 weights of row r of eight. */
static void pack_block(uint32_t *dst, const uint8_t *w, unsigned r, unsigned type) {
    const unsigned bytes = vy_expert_block(type);
    if ((type >= Q2_K && type <= Q6_K) || type == IQ4_XS) {
        const unsigned n = bytes / 4;
        for (unsigned j = 0; j < n; j++) dst[8 * j + r] = rd32(w + 4 * j);
        if (bytes % 4) memcpy((uint8_t *)(dst + 8 * n) + 2 * r, w + 4 * n, 2);
        return;
    }
    if (type == Q2_0) {
        /* Four blocks of 64: their scales first, then the codes. */
        for (unsigned s = 0; s < 4; s++) {
            memcpy((uint8_t *)(dst + 8 * (s / 2) + r) + 2 * (s % 2), w + 18 * s, 2);
            for (unsigned j = 0; j < 4; j++) dst[8 * (2 + 4 * s + j) + r] = rd32(w + 18 * s + 2 + 4 * j);
        }
        return;
    }
    if (type == IQ1_M) {
        /* 32 bytes of codes, 16 of high bits, then four half words: two scales
         * each, and a quarter of the block's own scale above them. */
        uint32_t sc[4];
        for (unsigned k = 0; k < 4; k++) sc[k] = rd16(w + 48 + 2 * k);
        const uint16_t d = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        for (unsigned k = 0; k < 4; k++) sc[k] &= 0xfffu;
        const uint16_t high = (uint16_t)((sc[2] >> 8) | (sc[3] << 4));
        memcpy(dst + 8 * r, w, 32);
        memcpy(dst + 64 + 4 * r, w + 32, 16);
        dst[96 + r] = sc[0] | (sc[1] << 12) | (sc[2] << 24);
        memcpy((uint8_t *)(dst + 104) + 2 * r, &high, 2);
        memcpy((uint8_t *)(dst + 108) + 2 * r, &d, 2);
        return;
    }
    memcpy((uint8_t *)(dst + 2 * bytes - 4) + 2 * r, w, 2);
    if (type == 21) {
        for (unsigned g = 0; g < 8; g++) {
            uint32_t *q = dst + 27 * g;
            memcpy(q + 2 * r, w + 2 + 8 * g, 8);
            q[16 + r] = rd32(w + 74 + 4 * g);
            ((uint8_t *)(q + 24))[r] = w[66 + g];
            const uint32_t sc = ((w[106 + g / 2] >> (4 * (g % 2))) & 15u) << (4 * r);
            q[26] = r ? q[26] | sc : sc;
        }
        return;
    }
    if (type == 18 || type == 22) {
        uint32_t lo[8] = {0}, hi[8] = {0}, ctl[8] = {0};
        for (unsigned g = 0; g < 8; g++) {
            const unsigned shift = 8 * (g % 4);
            if (type == 18) {
                const uint32_t control = rd32(w + 66 + 4 * g);
                for (unsigned j = 0; j < 8; j++) (g < 4 ? lo : hi)[j] |= (uint32_t)w[2 + 8 * g + j] << shift;
                for (unsigned j = 0; j < 4; j++) ctl[2 * j + g / 4] |= ((control >> (7 * j)) & 127u) << (7 * (g % 4));
                ctl[g] |= control & 0xf0000000u;
            } else {
                for (unsigned j = 0; j < 4; j++) {
                    lo[2 * j + g / 4] |= (uint32_t)w[2 + 4 * g + j] << shift;
                    hi[2 * j + g / 4] |= (uint32_t)w[34 + 4 * g + j] << shift;
                }
                ctl[g / 2] |= ((uint32_t)w[66 + g] | ((uint32_t)w[74 + g] << 8)) << (16 * (g % 2));
            }
        }
        const unsigned n = type == 18 ? 8 : 4;
        memcpy(dst + 8 * r, lo, 32);
        memcpy(dst + 64 + 8 * r, hi, 32);
        memcpy(dst + 128 + n * r, ctl, 4 * n);
        return;
    }
    for (unsigned g = 0; g < 8; g++) {
        uint32_t *q = dst + g * ((bytes - 2) / 4);
        if (type == 16) {
            q[r] = rd32(w + 2 + 8 * g);
            q[8 + r] = rd32(w + 6 + 8 * g);
        } else {
            memcpy(q + 2 * r, w + 2 + 8 * g, 8);
            ((uint8_t *)(q + 16))[r] = w[66 + g];
        }
    }
}

/* A matrix of one expert, from the GGUF's type to the stored one, eight rows side by side. */
static void pack_rows(uint8_t *to, const uint8_t *from, unsigned was, unsigned type, unsigned rows, unsigned blocks) {
    const unsigned bytes = vy_expert_block(type), step = (unsigned)type_bytes(was, 256);
    uint8_t other[256];
    for (unsigned row = 0; row < rows; row++) for (unsigned b = 0; b < blocks; b++, from += step) {
        if (was == IQ1_S) iq1_s_to_m(other, from);
        else if (was == Q4_0) q4_0_to_q6(other, from);
        else if (was == Q8_0) q8_0_to_q6(other, from);
        pack_block((uint32_t *)to + (size_t)(row / 8 * blocks + b) * 2 * bytes, was == type ? from : other, row % 8, type);
    }
}

/* ------------------------------------------------- a GGUF's header */

struct tensor { uint64_t offset, dim[4]; uint32_t type, dims; };
struct place { uint64_t offset, bytes, field, weights; uint32_t type; bool expert, table; }; /* a tensor's data, and where the header says so */
struct gguf {
    const uint8_t *data;
    uint64_t size, at, base, alignment, places;
    bool bad, more;
    char arch[32];
    uint32_t drafts;
    struct place *place;
    struct tensor embedding, table, part[VY_EXPERT_LAYERS][3];
};

static void ends(struct gguf *g) { g->bad = g->more = true; }

static uint64_t take(struct gguf *g, unsigned n) {
    uint64_t v = 0;
    if (g->bad) return 0;
    if (g->size - g->at < n) { ends(g); return 0; }
    memcpy(&v, g->data + g->at, n);
    g->at += n;
    return v;
}

static const char *text(struct gguf *g, uint64_t *n) {
    *n = take(g, 8);
    if (!g->bad && *n > 1u << 30) g->bad = true;
    if (!g->bad && g->size - g->at < *n) ends(g);
    if (g->bad) { *n = 0; return ""; }
    const char *s = (const char *)g->data + g->at;
    g->at += *n;
    return s;
}

static void skip(struct gguf *g, uint32_t type) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t n;
    if (type == 8) text(g, &n);
    else if (type == 9) {
        type = (uint32_t)take(g, 4), n = take(g, 8);
        if (g->bad) return;
        if (type == 8) while (n-- && !g->bad) skip(g, type);
        else if (type >= 13 || type == 9 || n > 1u << 30) g->bad = true;
        else if (n > (g->size - g->at) / size[type]) ends(g);
        else g->at += n * size[type];
    } else if (type < 13) take(g, size[type]);
    else g->bad = true;
}

/* 1, 0 if it goes on after what is there, -1 if it is not a GGUF. */
static int parse(struct gguf *g) {
    uint32_t alignment = 32;
    const uint32_t magic = (uint32_t)take(g, 4);
    if (!g->bad && magic != 0x46554747u) return -1;
    take(g, 4);
    uint64_t tensors = take(g, 8), keys = take(g, 8), n;
    while (!g->bad && keys--) {
        const char *key = text(g, &n);
        const uint32_t type = (uint32_t)take(g, 4);
        if (g->bad) break;
#define IS(name) (n == sizeof name - 1 && !memcmp(key, name, sizeof name - 1))
        if (IS("general.alignment") && type == 4) alignment = (uint32_t)take(g, 4);
        else if (IS("qwen4exp.nextn_predict_layers") && type == 4) g->drafts = (uint32_t)take(g, 4);
        else if (IS("general.architecture") && type == 8) {
            const char *s = text(g, &n);
            snprintf(g->arch, sizeof g->arch, "%.*s", (int)(n < 31 ? n : 31), s);
        } else skip(g, type);
#undef IS
    }
    if (g->bad) return g->more ? 0 : -1;
    if (!alignment || alignment > 1u << 20 || !tensors || tensors > 1u << 20 || !(g->place = calloc(tensors, sizeof *g->place))) return -1;
    while (!g->bad && tensors--) {
        static const char *parts[] = {"gate", "up", "down"};
        char name[64], want[64];
        const char *s = text(g, &n);
        struct tensor t = {0};
        snprintf(name, sizeof name, "%.*s", (int)(n < 63 ? n : 63), s);
        t.dims = (uint32_t)take(g, 4);
        if (t.dims > 4) return -1;
        struct place *here = &g->place[g->places++];
        here->weights = 1;
        for (uint32_t i = 0; i < t.dims; i++) {
            t.dim[i] = take(g, 8);
            if (t.dim[i] > 1ull << 40 || (t.dim[i] && here->weights > (1ull << 50) / t.dim[i])) return -1;
            here->weights *= t.dim[i];
        }
        here->type = t.type = (uint32_t)take(g, 4);
        here->field = g->at; /* the type is in the four bytes before */
        here->offset = t.offset = take(g, 8);
        if (!strcmp(name, "token_embd.weight")) g->embedding = t;
        if (!strcmp(name, "per_layer_token_embd.weight")) g->table = t, here->table = true;
        unsigned layer;
        if (sscanf(name, "blk.%u.", &layer) != 1 || layer >= VY_EXPERT_LAYERS) continue;
        for (int i = 0; i < 3; i++) {
            snprintf(want, sizeof want, "blk.%u.ffn_%s_exps.weight", layer, parts[i]);
            if (strcmp(name, want)) continue;
            if (!g->bad && g->part[layer][i].dims) return -1; /* twice the same name */
            g->part[layer][i] = t, here->expert = true;
        }
    }
    if (g->bad) return g->more ? 0 : -1;
    g->alignment = alignment;
    g->base = (g->at + alignment - 1) / alignment * alignment;
    return 1;
}

/* ------------------------------------------ what goes where, and how */

enum output { IN_PIECES, IN_REST, IN_TABLE, NOWHERE }; /* the pack's pieces, its model.gguf or a plain file, the pieces of the n-grams */
enum { WIDER = 18 * 4096 };
struct region {
    uint64_t from, bytes, to; /* of the file, and where that goes. Of experts: where it goes in a record */
    uint64_t twice;           /* if not 0: also to there in the pieces */
    uint32_t unit;            /* taken whole, so many bytes at a time; 0: any number */
    uint8_t output, layer, part;
    bool wider;               /* Q4_0 that becomes Q8_0 */
    bool first, last;         /* of a layer's experts, if no other layer's are between them */
};

struct plan {
    struct vy_expert_header head;
    struct gguf g;
    struct region *region;
    uint32_t regions;
    uint8_t *header;               /* of model.gguf */
    uint64_t rest, experts, table; /* bytes of the three outputs */
    uint32_t was[VY_EXPERT_LAYERS][3];            /* the types in the GGUF */
    uint16_t where[VY_EXPERT_LAYERS][VY_EXPERTS]; /* the place of each expert */
};

static int by_offset(const void *a, const void *b) {
    const uint64_t x = ((const struct place *)a)->offset, y = ((const struct place *)b)->offset;
    return (x > y) - (x < y);
}

static uint64_t pages(uint64_t bytes) { return (bytes + VY_EXPERT_ALIGN - 1) / VY_EXPERT_ALIGN * VY_EXPERT_ALIGN; }

/* The most used first, and of equals the first. */
static void sort_uses(struct vy_expert_layer *l) {
    for (int i = 1; i < VY_EXPERTS; i++) {
        const uint16_t e = l->order[i];
        int k = i;
        for (; k && l->use[l->order[k - 1]] < l->use[e]; k--) l->order[k] = l->order[k - 1];
        l->order[k] = e;
    }
}

/* The head of the pieces: where the embeddings and each layer's experts are. */
static bool plan_head(struct plan *p, uint64_t file_bytes, FILE *counts, char why[VY_PACK_WHY]) {
    struct vy_expert_header *head = &p->head;
    struct gguf *g = &p->g;
    if (strcmp(g->arch, "qwen4exp")) return because(why, "It is not a Qwen4 35B A3B but %s", g->arch[0] ? g->arch : "of an unknown kind");
    memcpy(head->magic, "NXEXPRT1", 8);
    head->header_bytes = sizeof *head;
    head->model_bytes = file_bytes;
    uint64_t at = pages(sizeof *head);
    const struct tensor *e = &g->embedding;
    const uint32_t embedding = e->type == Q4_0 ? Q8_0 : e->type;
    if (e->dims != 2 || !e->dim[0] || e->dim[0] > 1u << 16 || !e->dim[1] || e->dim[1] > 1u << 24) return because(why, "It has no token embeddings: the file is only part of a model");
    if (reads(e->type) && e->type != 26) head->embedding_row = (uint32_t)type_bytes(embedding, e->dim[0]);
    if (!head->embedding_row) return because(why, "Its token embeddings are of type %s, which Veyra does not read", type_name(e->type));
    head->embedding = at, head->embedding_type = embedding, head->embedding_rows = (uint32_t)e->dim[1];
    at = pages(at + (uint64_t)head->embedding_row * head->embedding_rows);
    uint32_t all = 0;
    while (all < VY_EXPERT_LAYERS && g->part[all][0].dims) all++;
    if (!all) return because(why, "It has no experts");
    for (uint32_t l = all; l < VY_EXPERT_LAYERS; l++) for (int i = 0; i < 3; i++)
        if (g->part[l][i].dims) return because(why, "Layer %u lacks experts: the file is only part of a model", all);
    for (; head->layers < all; head->layers++) {
        const uint32_t l = head->layers;
        struct vy_expert_layer *to = &head->layer[l];
        double sum = 0, use[VY_EXPERTS];
        for (int i = 0; i < 3; i++) {
            const struct tensor *t = &g->part[l][i];
            if (!t->dims) return because(why, "Layer %u lacks experts: the file is only part of a model", l);
            if (t->dims != 3 || !t->dim[0] || !t->dim[1] || t->dim[0] > 8192 || t->dim[1] > 8192 || t->dim[0] % 256 || t->dim[1] % 8)
                return because(why, "The experts of layer %u have another shape than those of Qwen4 35B A3B", l);
            if (t->dim[2] != VY_EXPERTS) return because(why, "It has %llu experts a layer, and Veyra needs %d", (unsigned long long)t->dim[2], VY_EXPERTS);
            const uint32_t type = stored_type(t->type, g->drafts && l + 1 == all);
            if (type == UINT32_MAX) return because(why, "Its experts are of type %s, which Veyra does not read from the drive", type_name(t->type));
            p->was[l][i] = t->type;
            to->type[i] = type;
            to->bytes[i] = (uint32_t)(t->dim[0] / 256 * t->dim[1] * vy_expert_block(type));
            to->record += to->bytes[i];
        }
        to->record = (uint32_t)pages(to->record);
        to->offset = at;
        at += (uint64_t)VY_EXPERTS * to->record;
        bool have = counts != NULL;
        const uint32_t *usual = !counts && l < 40 && all - (g->drafts != 0) == 40 ? vy_qwen4_uses[l] : NULL;
        for (int i = 0; i < VY_EXPERTS; i++) {
            use[i] = usual ? usual[i] : 1;
            if (have && fscanf(counts, "%lf", &use[i]) != 1) use[i] = 1, have = false; /* a draft layer has no counts */
            sum += use[i];
        }
        for (int i = 0; i < VY_EXPERTS; i++) to->use[i] = (float)(8 * use[i] / sum), to->order[i] = (uint16_t)i;
        sort_uses(to);
        for (int i = 0; i < VY_EXPERTS; i++) p->where[l][to->order[i]] = (uint16_t)i;
    }
    p->experts = at;
    if (at > 512ull * VY_EXPERT_PIECE) return because(why, "Its experts are too large");
    return true;
}

/* A header for the n-grams alone, whose rows start at a page of their own. */
static void table_header(const struct tensor *t, uint8_t to[VY_EXPERT_ALIGN]) {
    uint8_t *p = to;
#define PUT(type, value) do { const type v_ = (type)(value); memcpy(p, &v_, sizeof v_); p += sizeof v_; } while (0)
#define TEXT(s) do { PUT(uint64_t, sizeof s - 1); memcpy(p, s, sizeof s - 1); p += sizeof s - 1; } while (0)
    memset(to, 0, VY_EXPERT_ALIGN);
    PUT(uint32_t, 0x46554747u); PUT(uint32_t, 3); PUT(uint64_t, 1); PUT(uint64_t, 2);
    TEXT("general.architecture"); PUT(uint32_t, 8); TEXT("qwen4exp");
    TEXT("general.alignment"); PUT(uint32_t, 4); PUT(uint32_t, VY_EXPERT_ALIGN);
    TEXT("per_layer_token_embd.weight"); PUT(uint32_t, 2); PUT(uint64_t, t->dim[0]); PUT(uint64_t, t->dim[1]); PUT(uint32_t, t->type); PUT(uint64_t, 0);
#undef PUT
#undef TEXT
}

/* The layer and part of an expert tensor. */
static void part_at(const struct gguf *g, uint64_t offset, uint32_t *layer, uint32_t *part) {
    for (*layer = 0; *layer < VY_EXPERT_LAYERS; ++*layer) for (*part = 0; *part < 3; ++*part)
        if (g->part[*layer][*part].dims && g->part[*layer][*part].offset == offset) return;
    *layer = *part = 0; /* cannot be: every expert tensor has a part of its own */
}

/* Where every byte of the file goes. model.gguf has the same header, but says that the experts' data, and that of the
 * n-grams, comes after the end of the file. */
static bool plan_regions(struct plan *p, uint64_t file_bytes, const uint8_t *start, bool table, char why[VY_PACK_WHY]) {
    struct gguf *g = &p->g;
    qsort(g->place, g->places, sizeof *g->place, by_offset);
    if (g->base > file_bytes) return because(why, "The file ends before its tensors");
    const uint64_t all = file_bytes - g->base;
    for (uint64_t i = 0; i < g->places; i++) {
        struct place *t = &g->place[i];
        const uint64_t end = i + 1 < g->places ? g->place[i + 1].offset : all, needs = type_bytes(t->type, t->weights);
        if (!t->expert && !t->table && (!reads(t->type) || !needs)) return because(why, "It has tensors of type %s, which Veyra does not read", type_name(t->type));
        if (end < t->offset || end > all || end - t->offset < needs) return because(why, "The file is incomplete or damaged");
        t->bytes = end - t->offset;
    }
    if (!(p->region = calloc(3 * g->places + 1, sizeof *p->region)) || !(p->header = malloc(g->base))) return because(why, "There is not enough memory");
    memcpy(p->header, start, g->base);
    uint64_t at = 0, next = g->base;
    for (int away = 0; away < 2; away++) {
        for (uint64_t i = 0; i < g->places; i++) {
            const struct place *t = &g->place[i];
            if ((t->expert || t->table) != (away != 0)) continue;
            uint32_t type = t->type, l, k;
            uint64_t bytes = t->bytes;
            if (t->expert) {
                part_at(g, t->offset, &l, &k);
                type = p->head.layer[l].type[k];
                if (type != t->type) bytes = (uint64_t)VY_EXPERTS * p->head.layer[l].bytes[k];
            } else if (t->type == Q4_0 && !t->table) type = Q8_0, bytes = type_bytes(Q8_0, t->weights);
            memcpy(p->header + t->field - 4, &type, 4);
            memcpy(p->header + t->field, &at, 8);
            at = (at + bytes + g->alignment - 1) / g->alignment * g->alignment;
        }
        if (away) break;
        p->rest = pages(g->base + at);
        at = (p->rest - g->base + g->alignment - 1) / g->alignment * g->alignment;
    }
    p->head.rest = (uint32_t)(p->rest / VY_EXPERT_ALIGN);
    struct region *r = p->region;
    for (uint64_t i = 0; i < g->places; i++) {
        const struct place *t = &g->place[i];
        const uint64_t from = g->base + t->offset, exact = type_bytes(t->type, t->weights);
        uint64_t used = 0;
        if (from > next) *r++ = (struct region){.from = next, .bytes = from - next, .output = NOWHERE};
        if (t->expert) {
            uint32_t l, k;
            part_at(g, t->offset, &l, &k);
            const struct vy_expert_layer *e = &p->head.layer[l];
            used = exact;
            *r++ = (struct region){.from = from, .bytes = used, .unit = (uint32_t)(exact / VY_EXPERTS), .output = IN_PIECES, .layer = (uint8_t)l, .part = (uint8_t)k,
                                   .to = k == 0 ? 0 : k == 1 ? e->bytes[0] : (uint64_t)e->bytes[0] + e->bytes[1]};
        } else if (t->table) {
            if (table && g->table.dims == 2 && exact && (t->type == Q8_0 || t->type == IQ4_NL || t->type == BF16 || t->type == F16 || t->type == F32)) {
                used = exact;
                p->table = VY_EXPERT_ALIGN + exact;
                *r++ = (struct region){.from = from, .bytes = exact, .output = IN_TABLE, .to = VY_EXPERT_ALIGN};
            }
        } else {
            const bool embedding = t->offset == g->embedding.offset;
            uint64_t to;
            memcpy(&to, p->header + t->field, 8);
            to += g->base;
            if (t->type == Q4_0) {
                /* Units of 4096 blocks, and one with the others. */
                const uint64_t whole = exact / WIDER * WIDER, twice = embedding ? p->head.embedding : 0;
                used = exact;
                if (whole) *r++ = (struct region){.from = from, .bytes = whole, .output = IN_REST, .to = to, .twice = twice, .unit = WIDER, .wider = true};
                if (exact > whole)
                    *r++ = (struct region){.from = from + whole, .bytes = exact - whole, .output = IN_REST, .to = to + whole / 18 * 34,
                                           .twice = twice ? twice + whole / 18 * 34 : 0, .unit = (uint32_t)(exact - whole), .wider = true};
            } else {
                /* With what follows it up to the next tensor, as it is in the file. */
                used = t->bytes;
                if (embedding) *r++ = (struct region){.from = from, .bytes = exact, .output = IN_REST, .to = to, .twice = p->head.embedding};
                if (!embedding || used > exact)
                    *r++ = (struct region){.from = from + (embedding ? exact : 0), .bytes = used - (embedding ? exact : 0), .output = IN_REST, .to = to + (embedding ? exact : 0)};
            }
        }
        next = from + used;
    }
    if (next < file_bytes) *r++ = (struct region){.from = next, .bytes = file_bytes - next, .output = NOWHERE};
    p->regions = (uint32_t)(r - p->region);
    /* Layers whose experts follow each other. */
    struct region *run = NULL;
    int parts = 0;
    for (r = p->region; r < p->region + p->regions; r++) {
        if (!r->unit || r->output != IN_PIECES) continue;
        if (!run || run->layer != r->layer) run = r, parts = 0;
        if (++parts == 3) run->first = r->last = true;
    }
    return true;
}

static void plan_free(struct plan *p) {
    if (!p) return;
    free(p->g.place);
    free(p->region);
    free(p->header);
    free(p);
}

/* 1, 0 or -1 as vy_pack_look(). */
static int plan_make(struct plan **out, const uint8_t *start, size_t have, uint64_t file_bytes, FILE *counts, bool table, enum vy_pack_kind *kind,
                     char why[VY_PACK_WHY]) {
    struct plan *p = calloc(1, sizeof *p);
    *out = NULL;
    if (!p) { because(why, "There is not enough memory"); return -1; }
    p->g.data = start, p->g.size = have;
    int now = parse(&p->g);
    if (now == 1 && p->g.base > have) now = 0; /* padding is still to come */
    if (now == 0 && (have >= file_bytes || have > 256u << 20)) now = -1;
    if (now < 0) because(why, "It is not a GGUF Veyra can read, or it is damaged");
    if (now == 1 && kind) {
        bool experts = false;
        for (int l = 0; l < VY_EXPERT_LAYERS; l++) experts = experts || p->g.part[l][0].dims;
        *kind = experts && !strcmp(p->g.arch, "qwen4exp") ? VY_PACK_EXPERTS : p->g.table.dims && !p->g.embedding.dims ? VY_PACK_PIECES : VY_PACK_FILE;
    }
    if (now == 1 && !(plan_head(p, file_bytes, counts, why) && plan_regions(p, file_bytes, start, table, why))) now = -1;
    p->g.data = NULL;
    if (now == 1) *out = p;
    else plan_free(p);
    return now;
}

int vy_pack_look(const void *start, size_t have, uint64_t file_bytes, struct vy_pack_about *about, char why[VY_PACK_WHY]) {
    struct plan *p;
    memset(about, 0, sizeof *about);
    about->kind = VY_PACK_FILE;
    const int now = plan_make(&p, start, have, file_bytes, NULL, false, &about->kind, why);
    if (now != 1) return now;
    *about = (struct vy_pack_about){.kind = about->kind, .header = p->g.base, .rest = p->rest, .experts = p->experts, .embeddings = (uint64_t)p->head.embedding_row * p->head.embedding_rows, .layers = p->head.layers, .drafts = p->g.drafts != 0, .table = p->g.table.dims != 0};
    uint32_t seen[3][64] = {{0}};
    for (uint32_t l = 0; l + about->drafts < p->head.layers; l++) {
        const struct vy_expert_layer *e = &p->head.layer[l];
        if (e->record > about->record) about->record = e->record;
        for (int k = 0; k < 3; k++) if (++seen[k][e->type[k] & 63] > seen[k][about->type[k] & 63]) about->type[k] = e->type[k];
    }
    plan_free(p);
    return 1;
}

/* ------------------------------------------------------- the outputs */

enum { OPEN = 6, HELPERS = 16, NAME = 1100 };
struct kept { /* what vy_pack_keep() writes */
    char magic[8];
    uint32_t bytes, kind;
    uint64_t file_bytes, done;
    char tag[96];
    struct vy_sha256 hash;
    uint32_t table, check;
};

struct vy_pack {
    char path[1024], why[VY_PACK_WHY];
    enum vy_pack_kind kind;
    bool tagged, table, planned, failed;
    int threads;
    uint64_t file_bytes, done;
    char tag[96];
    struct vy_sha256 hash;
    struct plan *plan;
    struct region whole;           /* the only one of a file that stays as it is */
    uint32_t at;                   /* the region of the byte `done` */
    uint8_t *start;                /* of the file, until the header is there */
    size_t start_have, start_room, try_at;
    uint8_t *held;                 /* the start of a unit */
    uint32_t held_have;
    uint8_t *made[HELPERS + 1];    /* a unit on its way out, for each thread */
    uint8_t *layer;                /* a layer's experts, if they are written in one go */
    bool layers, holding;          /* wanted; and some of them have come */
    struct { uint64_t done; struct vy_sha256 hash; } sure; /* the byte that layer starts with */
    uint64_t kept;
    pthread_mutex_t mu;
    struct { struct vy_file *file; int output, piece; uint64_t used; } open[OPEN];
    uint64_t turn;
    FILE *counts;
};

static bool stop(struct vy_pack *t, const char *what) { t->failed = true; return because(t->why, "%s", what); }
static bool fail(struct vy_pack *t, const char *what, const char *name) {
    const int error = errno;
    pthread_mutex_lock(&t->mu);
    if (t->failed) ;
    else if (error == ENOSPC) because(t->why, "The drive is full");
    else because(t->why, "%s %.120s: %s", what, name, strerror(error));
    t->failed = true;
    pthread_mutex_unlock(&t->mu);
    return false;
}

/* Until a folder is ready, its first piece ends in .part: then nothing takes it for a whole one. */
static void name_of(char to[NAME], const char *path, enum vy_pack_kind kind, int output, int piece, bool ready) {
    if (output == IN_REST) snprintf(to, NAME, kind == VY_PACK_FILE ? "%s%s" : "%s/model.gguf%s", path, ready ? "" : ".part");
    else snprintf(to, NAME, "%s%s/part-%03d%s", path, output == IN_TABLE ? "-ngram" : "", piece, piece || ready ? "" : ".part");
}
static void note_name(char to[NAME], const char *path, enum vy_pack_kind kind, const char *what) {
    snprintf(to, NAME, kind == VY_PACK_FILE ? "%s.part.%s" : "%s/%s", path, what);
}
static const char *const notes[] = {"state", "state.new", "header"};

static bool there(const char *name) { struct stat st; return stat(name, &st) == 0; }
static uint64_t size_of(const char *name) { struct stat st; return stat(name, &st) ? 0 : (uint64_t)st.st_size; }
static uint64_t least(uint64_t a, uint64_t b) { return a < b ? a : b; }

static bool shut(struct vy_pack *t, int i) {
    struct vy_file *f = t->open[i].file;
    if (!f) return true;
    t->open[i].file = NULL;
    const bool ok = (!t->tagged || vy_file_sync(f)) || fail(t, "Cannot write to", t->path);
    return (vy_file_close(f) || fail(t, "Cannot write to", t->path)) && ok;
}

/* The file for a place in an output, open. It stays open while the next OPEN - 1 others are asked for. */
static struct vy_file *file_for(struct vy_pack *t, int output, int piece) {
    int at = 0;
    pthread_mutex_lock(&t->mu);
    for (int i = 0; i < OPEN; i++) {
        if (t->open[i].file && t->open[i].output == output && t->open[i].piece == piece) {
            struct vy_file *f = t->open[i].file;
            t->open[i].used = ++t->turn;
            pthread_mutex_unlock(&t->mu);
            return f;
        }
        if (t->open[at].file && (!t->open[i].file || t->open[i].used < t->open[at].used)) at = i;
    }
    pthread_mutex_unlock(&t->mu);
    if (!shut(t, at)) return NULL;
    char name[NAME];
    name_of(name, t->path, t->kind, output, piece, false);
    struct vy_file *f = vy_file_open(name, false);
    if (!f) { fail(t, "Cannot write", name); return NULL; }
    t->open[at].file = f, t->open[at].output = output, t->open[at].piece = piece, t->open[at].used = ++t->turn;
    return f;
}

static bool put(struct vy_pack *t, int output, uint64_t at, const void *data, uint64_t bytes) {
    const uint8_t *p = data;
    while (bytes) {
        const bool cut = output != IN_REST;
        const uint64_t in = cut ? at % VY_EXPERT_PIECE : at, n = least(cut ? VY_EXPERT_PIECE - in : 1u << 30, bytes);
        struct vy_file *f = file_for(t, output, cut ? (int)(at / VY_EXPERT_PIECE) : 0);
        if (!f) return false;
        if (!vy_file_write(f, p, (size_t)n, in)) return fail(t, "Cannot write to", t->path);
        p += n, bytes -= n, at += n;
    }
    return true;
}

/* The files of an output at their last size, so that every expert can go to its place. What is not written after that may
 * hold anything: the PS5 does not clear it. */
static bool sized(struct vy_pack *t, int output, uint64_t bytes) {
    const uint64_t step = output == IN_REST ? bytes : VY_EXPERT_PIECE;
    for (uint64_t at = 0; at < bytes; at += step) {
        char name[NAME];
        name_of(name, t->path, t->kind, output, (int)(at / step), false);
        struct vy_file *f = vy_file_open(name, false);
        if (!f) return fail(t, "Cannot write", name);
        const bool ok = vy_file_size(f, least(step, bytes - at)) || fail(t, "Cannot make room for", name);
        if (!vy_file_close(f) || !ok) return fail(t, "Cannot make room for", name);
    }
    return true;
}

static bool folder(struct vy_pack *t, const char *name) { return !mkdir(name, 0777) || errno == EEXIST || fail(t, "Cannot make the folder", name); }

/* A small file, on the drive when this returns. */
static bool write_note(struct vy_pack *t, const char *name, const void *data, size_t bytes) {
    struct vy_file *f = vy_file_open(name, true);
    const bool ok = (f && vy_file_write(f, data, bytes, 0) && vy_file_sync(f)) || fail(t, "Cannot write", name);
    return (vy_file_close(f) || fail(t, "Cannot write", name)) && ok;
}

/* Memory for the units. */
static bool plan_room(struct vy_pack *t) {
    const struct plan *p = t->plan;
    uint32_t held = 0, made = 0;
    for (uint32_t i = 0; i < p->regions; i++) {
        const struct region *r = &p->region[i];
        const uint32_t out = r->wider ? r->unit / 18 * 34 : r->unit ? p->head.layer[r->layer].bytes[r->part] + VY_EXPERT_ALIGN : 0;
        if (r->unit > held) held = r->unit;
        if (out > made) made = out;
    }
    if (held && !(t->held = malloc(held))) return stop(t, "There is not enough memory");
    for (int i = 0; i <= t->threads; i++) if (made && !(t->made[i] = malloc(made))) return stop(t, "There is not enough memory");
    return true;
}

/* Zeros from *at to there, and *at moves behind what comes next. */
static bool clear_to(struct vy_pack *t, int output, uint64_t *at, uint64_t to, uint64_t next) {
    static const uint8_t zeros[VY_EXPERT_ALIGN];
    for (uint64_t n; *at < to; *at += n) {
        n = least(sizeof zeros, to - *at);
        if (!put(t, output, *at, zeros, n)) return false;
    }
    *at = to + next;
    return true;
}
/* What lies between the parts. The end of each expert's record is written with it. */
static bool clear_gaps(struct vy_pack *t) {
    const struct plan *p = t->plan;
    uint64_t at = p->g.base;
    for (uint32_t i = 0; i < p->regions; i++) {
        const struct region *r = &p->region[i];
        if (r->output == IN_REST && !clear_to(t, IN_REST, &at, r->to, r->wider ? r->bytes / 18 * 34 : r->bytes)) return false;
    }
    if (!clear_to(t, IN_REST, &at, p->rest, 0)) return false;
    at = sizeof p->head;
    if (!clear_to(t, IN_PIECES, &at, p->head.embedding, (uint64_t)p->head.embedding_row * p->head.embedding_rows)) return false;
    for (uint32_t l = 0; l < p->head.layers; l++)
        if (!clear_to(t, IN_PIECES, &at, p->head.layer[l].offset, (uint64_t)VY_EXPERTS * p->head.layer[l].record)) return false;
    return clear_to(t, IN_PIECES, &at, p->experts, 0);
}

static bool plan_begin(struct vy_pack *t) {
    const struct plan *p = t->plan;
    if (!plan_room(t) || !sized(t, IN_PIECES, p->experts) || !sized(t, IN_REST, p->rest) || !clear_gaps(t)) return false;
    if (!put(t, IN_REST, 0, p->header, p->g.base) || !put(t, IN_PIECES, 0, &p->head, sizeof p->head)) return false;
    if (p->table) {
        char name[NAME];
        uint8_t head[VY_EXPERT_ALIGN];
        snprintf(name, sizeof name, "%s-ngram", t->path);
        table_header(&p->g.table, head);
        if (!folder(t, name) || !put(t, IN_TABLE, 0, head, sizeof head)) return false;
    }
    return true;
}

/* ------------------------------------------------------ taking bytes */

struct batch { struct vy_pack *t; const struct region *r; const uint8_t *from; uint32_t first, count; atomic_uint next, thread; };
enum { STRIPE = 8 << 20 };

static bool unit(struct vy_pack *t, const struct region *r, uint32_t i, const uint8_t *from, uint8_t *to) {
    if (r->wider) {
        const uint64_t blocks = r->unit / 18, at = (uint64_t)i * blocks * 34;
        q4_0_to_q8(to, from, blocks);
        return put(t, IN_REST, r->to + at, to, blocks * 34) && (!r->twice || put(t, IN_PIECES, r->twice + at, to, blocks * 34));
    }
    const struct vy_expert_layer *l = &t->plan->head.layer[r->layer];
    const struct tensor *m = &t->plan->g.part[r->layer][r->part];
    const uint64_t at = (uint64_t)t->plan->where[r->layer][i] * l->record + r->to;
    if (t->holding) to = t->layer + at;
    pack_rows(to, from, t->plan->was[r->layer][r->part], l->type[r->part], (unsigned)m->dim[1], (unsigned)m->dim[0] / 256);
    if (t->holding) return true;
    const uint32_t rest = r->part == 2 ? l->record - (uint32_t)r->to - l->bytes[2] : 0; /* less than a page */
    memset(to + l->bytes[r->part], 0, rest);
    return put(t, IN_PIECES, l->offset + at, to, l->bytes[r->part] + rest);
}

/* Makes room for a whole layer. Without the memory each expert is written by itself. */
static void hold(struct vy_pack *t, const struct region *r) {
    if (!t->layers) return;
    if (!t->layer) {
        uint64_t most = 0;
        for (uint32_t l = 0; l < t->plan->head.layers; l++) if (t->plan->head.layer[l].record > most) most = t->plan->head.layer[l].record;
        if (!(t->layer = malloc(VY_EXPERTS * most))) { t->layers = false; return; }
    }
    const struct vy_expert_layer *l = &t->plan->head.layer[r->layer];
    const uint32_t used = l->bytes[0] + l->bytes[1] + l->bytes[2];
    for (int i = 0; i < VY_EXPERTS; i++) memset(t->layer + (size_t)i * l->record + used, 0, l->record - used);
    t->holding = true;
    t->sure.done = t->done, t->sure.hash = t->hash;
}

static bool release(struct vy_pack *t, const struct region *r) {
    const struct vy_expert_layer *l = &t->plan->head.layer[r->layer];
    const uint64_t bytes = (uint64_t)VY_EXPERTS * l->record;
    for (uint64_t at = 0, n; at < bytes; at += n) {
        n = least(STRIPE - (l->offset + at) % STRIPE, bytes - at);
        if (!put(t, IN_PIECES, l->offset + at, t->layer + at, n)) return false;
    }
    t->holding = false;
    return true;
}

static void *batch_main(void *arg) {
    struct batch *b = arg;
    uint8_t *to = b->t->made[atomic_fetch_add(&b->thread, 1)];
    for (uint32_t i; (i = atomic_fetch_add(&b->next, 1)) < b->count;)
        if (!unit(b->t, b->r, b->first + i, b->from + (size_t)i * b->r->unit, to)) break;
    return NULL;
}

static bool units(struct vy_pack *t, const struct region *r, uint32_t first, uint32_t count, const uint8_t *from) {
    struct batch b = {.t = t, .r = r, .from = from, .first = first, .count = count};
    pthread_t thread[HELPERS];
    int n = 0;
    if (r->output == IN_PIECES && t->threads && count > 1) {
        /* Opened here: helpers must not close each other's files. */
        const struct vy_expert_layer *l = &t->plan->head.layer[r->layer];
        const uint64_t a = l->offset / VY_EXPERT_PIECE, z = (l->offset + (uint64_t)VY_EXPERTS * l->record - 1) / VY_EXPERT_PIECE;
        const bool few = t->holding || z - a < OPEN;
        for (uint64_t i = a; few && !t->holding && i <= z; i++) if (!file_for(t, IN_PIECES, (int)i)) return false;
        while (few && n < t->threads && n + 1 < (int)count && !pthread_create(&thread[n], NULL, batch_main, &b)) n++;
    }
    batch_main(&b);
    while (n) pthread_join(thread[--n], NULL);
    return !t->failed;
}

/* Collects the header. It is tried again whenever twice as much of it is there. */
static bool begin(struct vy_pack *t, const uint8_t *data, size_t bytes) {
    if (t->start_have + bytes > t->start_room) {
        const size_t need = t->start_have + bytes, room = need < 2 * t->start_room ? 2 * t->start_room : need;
        uint8_t *more = realloc(t->start, room);
        if (!more) return stop(t, "There is not enough memory");
        t->start = more, t->start_room = room;
    }
    memcpy(t->start + t->start_have, data, bytes);
    t->start_have += bytes;
    if (t->start_have < t->try_at && t->start_have < t->file_bytes) return true;
    t->try_at = 2 * t->start_have;
    const int now = plan_make(&t->plan, t->start, t->start_have, t->file_bytes, t->counts, t->table, NULL, t->why);
    if (now < 0) t->failed = true;
    if (now != 1) return now == 0;
    if (!plan_begin(t)) return false;
    const size_t base = (size_t)t->plan->g.base, more = t->start_have - base;
    if (t->tagged) {
        char name[NAME];
        note_name(name, t->path, t->kind, "header");
        if (!write_note(t, name, t->start, base)) return false;
        vy_sha256_add(&t->hash, t->start, base);
    }
    t->done = base;
    t->planned = true;
    uint8_t *start = t->start;
    t->start = NULL;
    const bool ok = vy_pack_bytes(t, start + base, more);
    free(start);
    return ok;
}

bool vy_pack_bytes(struct vy_pack *t, const void *data, size_t bytes) {
    const uint8_t *p = data;
    if (t->failed) return false;
    if (t->done + t->held_have + t->start_have * !t->planned + bytes > t->file_bytes) return stop(t, "More bytes came than the file has");
    if (!t->planned) return begin(t, p, bytes);
    while (bytes) {
        const struct region *r = t->plan ? &t->plan->region[t->at] : &t->whole;
        const uint64_t in = t->done - r->from;
        const uint8_t *from = p;
        size_t n;
        if (in == r->bytes) { t->at++; continue; }
        if (r->first && !in && !t->held_have && !t->holding) hold(t, r);
        if (!r->unit) {
            n = (size_t)least(r->bytes - in, bytes);
            if (r->output != NOWHERE && !put(t, r->output, r->to + in, p, n)) return false;
            if (r->twice && !put(t, IN_PIECES, r->twice + in, p, n)) return false;
            p += n, bytes -= n;
        } else if (t->held_have || bytes < r->unit) {
            const size_t some = (size_t)least(r->unit - t->held_have, bytes);
            memcpy(t->held + t->held_have, p, some);
            t->held_have += (uint32_t)some, p += some, bytes -= some;
            if (t->held_have < r->unit) return true;
            if (!units(t, r, (uint32_t)(in / r->unit), 1, t->held)) return false;
            from = t->held, n = r->unit, t->held_have = 0;
        } else {
            const uint32_t count = (uint32_t)least((r->bytes - in) / r->unit, bytes / r->unit);
            if (!units(t, r, (uint32_t)(in / r->unit), count, p)) return false;
            n = (size_t)count * r->unit;
            p += n, bytes -= n;
        }
        if (t->tagged) vy_sha256_add(&t->hash, from, n);
        t->done += n;
        if (t->holding && r->last && t->done == r->from + r->bytes && !release(t, r)) return false;
    }
    return true;
}

/* ------------------------------------------------- keeping and ending */

static uint32_t check_of(const struct kept *k) {
    uint32_t h = 2166136261u;
    for (const uint8_t *p = (const uint8_t *)k, *end = (const uint8_t *)&k->check; p < end; p++) h = (h ^ *p) * 16777619u;
    return h;
}

bool vy_pack_keep(struct vy_pack *t) {
    if (t->failed) return false;
    if (!t->tagged || !t->planned) return true;
    for (int i = 0; i < OPEN; i++) if (t->open[i].file && !vy_file_sync(t->open[i].file)) return fail(t, "Cannot write to", t->path);
    struct kept k;
    memset(&k, 0, sizeof k);
    memcpy(k.magic, "VYPACK01", 8);
    k.bytes = sizeof k, k.kind = t->kind, k.file_bytes = t->file_bytes, k.table = t->table;
    k.done = t->holding ? t->sure.done : t->done, k.hash = t->holding ? t->sure.hash : t->hash;
    memcpy(k.tag, t->tag, sizeof k.tag);
    k.check = check_of(&k);
    char name[NAME], old[NAME];
    note_name(name, t->path, t->kind, "state.new");
    note_name(old, t->path, t->kind, "state");
    if (!write_note(t, name, &k, sizeof k) || (rename(name, old) && !fail(t, "Cannot write", name))) return false;
    t->kept = k.done;
    return true;
}

uint64_t vy_pack_done(const struct vy_pack *t) { return t->done; }
uint64_t vy_pack_kept(const struct vy_pack *t) { return t->kept; }
const char *vy_pack_why(const struct vy_pack *t) { return t->why; }
bool vy_pack_hash(struct vy_pack *t, uint8_t sha256[32]) {
    if (!t->tagged || t->failed || t->done != t->file_bytes) return false;
    vy_sha256_end(t->hash, sha256);
    return true;
}

void vy_pack_forget(const char *path, enum vy_pack_kind kind) {
    char name[NAME];
    for (int output = IN_PIECES; kind != VY_PACK_FILE && output <= IN_TABLE; output += IN_TABLE - IN_PIECES) {
        /* What has its last name is whole, and stays. */
        name_of(name, path, kind, output, 0, false);
        if (!there(name)) continue;
        unlink(name);
        for (int i = 1; i < 512; i++) { name_of(name, path, kind, output, i, false); unlink(name); }
        if (output == IN_TABLE) snprintf(name, sizeof name, "%s-ngram", path), rmdir(name);
    }
    if (kind != VY_PACK_PIECES) name_of(name, path, kind, IN_REST, 0, false), unlink(name);
    for (int i = 0; i < 3; i++) note_name(name, path, kind, notes[i]), unlink(name);
    if (kind != VY_PACK_FILE) rmdir(path); /* fails if anything else is in it */
}

/* Gives everything its last name; what makes it a model comes last. */
static bool ready(struct vy_pack *t) {
    char from[NAME], to[NAME];
    static const int order[] = {IN_TABLE, IN_PIECES, IN_REST};
    for (int i = 0; i < 3; i++) {
        const int output = order[i];
        if (output == IN_TABLE ? !t->plan || !t->plan->table : output == IN_PIECES ? t->kind == VY_PACK_FILE : t->kind == VY_PACK_PIECES) continue;
        name_of(from, t->path, t->kind, output, 0, false);
        name_of(to, t->path, t->kind, output, 0, true);
        if (rename(from, to)) return fail(t, "Cannot name", to);
    }
    for (int i = 0; i < 3; i++) note_name(from, t->path, t->kind, notes[i]), unlink(from);
    return true;
}

bool vy_pack_close(struct vy_pack *t, enum vy_pack_end end) {
    if (!t) return false;
    bool ok = !t->failed;
    if (end == VY_PACK_READY) ok = ok && t->done == t->file_bytes && vy_pack_keep(t);
    for (int i = 0; i < OPEN; i++) ok = shut(t, i) && ok;
    if (end == VY_PACK_READY) ok = ok && ready(t);
    if (end == VY_PACK_FORGET) vy_pack_forget(t->path, t->kind);
    plan_free(t->plan);
    free(t->start);
    free(t->held);
    free(t->layer);
    for (int i = 0; i <= HELPERS; i++) free(t->made[i]);
    if (t->counts) fclose(t->counts);
    pthread_mutex_destroy(&t->mu);
    free(t);
    return ok;
}

/* What vy_pack_keep() left of the same file, if it is all there. */
static bool resume(struct vy_pack *t) {
    char name[NAME], other[NAME];
    struct kept k;
    note_name(name, t->path, t->kind, "state");
    int fd = open(name, O_RDONLY | O_BINARY);
    const bool good = fd >= 0 && pread(fd, &k, sizeof k, 0) == (ssize_t)sizeof k && !memcmp(k.magic, "VYPACK01", 8) && k.bytes == sizeof k &&
                      k.check == check_of(&k) && k.kind == (uint32_t)t->kind && k.file_bytes == t->file_bytes && k.done <= t->file_bytes &&
                      k.done == k.hash.bytes && !memcmp(k.tag, t->tag, sizeof k.tag) && k.table == t->table;
    if (fd >= 0) close(fd);
    if (!good) return false;
    if (t->kind == VY_PACK_FILE) {
        name_of(name, t->path, t->kind, IN_REST, 0, false);
        if (size_of(name) < k.done) return false;
    } else if (t->kind == VY_PACK_PIECES) {
        for (uint64_t at = 0; at < k.done; at += VY_EXPERT_PIECE) {
            name_of(name, t->path, t->kind, IN_PIECES, (int)(at / VY_EXPERT_PIECE), false);
            if (size_of(name) < least(VY_EXPERT_PIECE, k.done - at)) return false;
        }
    } else {
        /* If it ended between the last names, take them back. */
        for (int output = IN_PIECES; output <= IN_TABLE; output += IN_TABLE - IN_PIECES) {
            name_of(name, t->path, t->kind, output, 0, false);
            name_of(other, t->path, t->kind, output, 0, true);
            if (!there(name) && there(other) && (output == IN_PIECES || t->table)) rename(other, name);
        }
        note_name(name, t->path, t->kind, "header");
        const uint64_t bytes = size_of(name);
        uint8_t *start = bytes && bytes <= k.done ? malloc(bytes) : NULL;
        fd = start ? open(name, O_RDONLY | O_BINARY) : -1;
        bool ok = fd >= 0 && pread(fd, start, bytes, 0) == (ssize_t)bytes && plan_make(&t->plan, start, bytes, t->file_bytes, t->counts, t->table, NULL, t->why) == 1 &&
                  t->plan->g.base == bytes;
        if (fd >= 0) close(fd);
        free(start);
        for (uint64_t at = 0; ok && at < t->plan->experts; at += VY_EXPERT_PIECE) {
            name_of(name, t->path, t->kind, IN_PIECES, (int)(at / VY_EXPERT_PIECE), false);
            ok = size_of(name) == least(VY_EXPERT_PIECE, t->plan->experts - at);
        }
        if (ok) name_of(name, t->path, t->kind, IN_REST, 0, false), ok = size_of(name) == t->plan->rest;
        if (ok && t->plan->table) name_of(name, t->path, t->kind, IN_TABLE, 0, false), ok = there(name);
        if (!ok) { plan_free(t->plan); t->plan = NULL; return false; }
        plan_room(t); /* without memory it says so later, and nothing is lost */
    }
    t->done = t->kept = k.done, t->hash = k.hash, t->planned = true;
    while (t->plan && t->at < t->plan->regions && t->plan->region[t->at].from + t->plan->region[t->at].bytes <= t->done) t->at++;
    return true;
}

struct vy_pack *vy_pack_open(const char *path, const struct vy_pack_how *how, char why[VY_PACK_WHY]) {
    struct vy_pack *t = calloc(1, sizeof *t);
    char name[NAME];
    if (!t || strlen(path) >= sizeof t->path || !how->file_bytes) {
        because(why, "%s", !t ? "There is not enough memory" : how->file_bytes ? "The name is too long" : "The file is empty");
        free(t);
        return NULL;
    }
    snprintf(t->path, sizeof t->path, "%s", path);
    t->kind = how->kind, t->file_bytes = how->file_bytes, t->table = how->table && how->kind == VY_PACK_EXPERTS;
    t->threads = how->threads < 0 ? 0 : how->threads > HELPERS ? HELPERS : how->threads;
    t->layers = how->layers;
    t->tagged = how->tag != NULL;
    if (how->tag) snprintf(t->tag, sizeof t->tag, "%s", how->tag);
    t->try_at = 1 << 20;
    vy_sha256_init(&t->hash);
    pthread_mutex_init(&t->mu, NULL);
    t->whole = (struct region){.bytes = t->file_bytes, .output = t->kind == VY_PACK_FILE ? IN_REST : IN_PIECES};
    t->planned = t->kind != VY_PACK_EXPERTS;
    bool ok = !how->counts || (t->counts = fopen(how->counts, "r")) || because(t->why, "Cannot open %.150s", how->counts);
    if (ok) {
        name_of(name, path, t->kind, t->kind == VY_PACK_PIECES ? IN_PIECES : IN_REST, 0, true);
        if (there(name)) ok = because(t->why, "%.140s is there already. Delete it first", path);
        name_of(name, path, t->kind, IN_TABLE, 0, true);
        if (t->table && there(name)) t->table = false; /* one is enough */
    }
    if (ok && t->tagged && resume(t)) return t;
    if (ok) {
        vy_pack_forget(path, t->kind);
        if (t->counts) rewind(t->counts);
        ok = t->kind == VY_PACK_FILE || folder(t, path);
    }
    if (ok) return t;
    memcpy(why, t->why, VY_PACK_WHY);
    vy_pack_close(t, VY_PACK_LATER);
    return NULL;
}

/* ------------------------------------------------ from a file, and by hand */

bool vy_pack_file(const char *model, const char *path, const struct vy_pack_how *how, bool (*progress)(void *, uint64_t, uint64_t), void *arg,
                  char why[VY_PACK_WHY]) {
    enum { CHUNK = 64 << 20 };
    struct vy_pack_how with = *how;
    struct stat st;
    const int fd = open(model, O_RDONLY | O_BINARY);
    if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); return because(why, "Cannot open %.150s", model); }
    with.file_bytes = (uint64_t)st.st_size;
    uint8_t *chunk = malloc(CHUNK);
    struct vy_pack *t = chunk ? vy_pack_open(path, &with, why) : NULL;
    if (!chunk) because(why, "There is not enough memory");
    bool ok = t != NULL;
    for (uint64_t at = t ? t->done : 0; ok && at < with.file_bytes;) {
        const ssize_t n = pread(fd, chunk, CHUNK, (off_t)at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) ok = because(why, "Cannot read %.150s", model);
        else if (!vy_pack_bytes(t, chunk, (size_t)n)) ok = false, memcpy(why, t->why, VY_PACK_WHY);
        else if (at += (uint64_t)n, progress && !progress(arg, at, with.file_bytes)) ok = because(why, "Stopped");
    }
    if (ok && !vy_pack_keep(t)) ok = false, memcpy(why, t->why, VY_PACK_WHY);
    if (t && !vy_pack_close(t, ok ? VY_PACK_READY : VY_PACK_FORGET) && ok) ok = because(why, "Cannot finish %.150s", path);
    free(chunk);
    close(fd);
    return ok;
}

static bool print_progress(void *arg, uint64_t done, uint64_t all) {
    int *said = arg;
    const int now = (int)(done * 10 / all);
    if (now != *said) printf("%3d %%\n", 10 * now), fflush(stdout);
    *said = now;
    return true;
}

static int report(bool ok, const char *path, const char *why) {
    uint64_t bytes = 0;
    int pieces = 0;
    char name[NAME];
    if (!ok) { printf("FAIL %s\n", why); return 1; }
    for (; name_of(name, path, VY_PACK_PIECES, IN_PIECES, pieces, true), there(name); pieces++) bytes += size_of(name);
    printf("%s: %.2f GiB in %d pieces\n", path, bytes / 1073741824.0, pieces);
    return 0;
}

int vy_experts_pack(const char *model, const char *counts, const char *folder, bool table) {
    char why[VY_PACK_WHY] = "", name[NAME];
    int said = 0;
    const struct vy_pack_how how = {.kind = VY_PACK_EXPERTS, .counts = counts, .table = table, .threads = (int)sysconf(_SC_NPROCESSORS_ONLN) - 1, .layers = true};
    const bool ok = vy_pack_file(model, folder, &how, print_progress, &said, why);
    name_of(name, folder, VY_PACK_EXPERTS, IN_REST, 0, true);
    if (ok) printf("model.gguf: %.2f GiB, everything but the experts\n", size_of(name) / 1073741824.0);
    return report(ok, folder, why);
}

int vy_table_pack(const char *table, const char *folder) {
    enum { CHUNK = 16 << 20 };
    static const char want[] = "per_layer_token_embd.weight";
    char why[VY_PACK_WHY] = "";
    int said = 0;
    FILE *f = fopen(table, "rb");
    if (!f) { printf("FAIL Cannot open %s\n", table); return 1; }
    uint8_t *chunk = malloc(CHUNK);
    const size_t n = chunk ? fread(chunk, 1, CHUNK, f) : 0;
    bool found = false;
    if (n > sizeof want && !memcmp(chunk, "GGUF", 4))
        for (size_t i = 0; !found && i + sizeof want <= n; i++) found = !memcmp(chunk + i, want, sizeof want - 1);
    fclose(f);
    free(chunk);
    if (!found) { printf("FAIL %s is not a GGUF with n-grams\n", table); return 1; }
    const struct vy_pack_how how = {.kind = VY_PACK_PIECES};
    return report(vy_pack_file(table, folder, &how, print_progress, &said, why), folder, why);
}
