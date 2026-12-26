/* vy_experts_pack(): see vy_experts.h. The interleaved layouts are those of
 * Quarkstar's q36_vulkan.c (MIT, licenses/quarkstar.txt), and one for IQ1_M.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vy_experts.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint32_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

/* One block of 256 weights of row r of eight. */
static void pack_block(uint32_t *dst, const uint8_t *w, unsigned r, unsigned type) {
    const unsigned bytes = vy_expert_block(type);
    if ((type >= 12 && type <= 14) || type == 23) {
        const unsigned n = bytes / 4;
        for (unsigned j = 0; j < n; j++) dst[8 * j + r] = rd32(w + 4 * j);
        if (type == 14) memcpy((uint8_t *)(dst + 8 * n) + 2 * r, w + 4 * n, 2);
        return;
    }
    if (type == 29) {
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

static void pack_rows(uint8_t *to, const uint8_t *from, unsigned type, unsigned rows, unsigned blocks) {
    const unsigned bytes = vy_expert_block(type);
    for (unsigned row = 0; row < rows; row++)
        for (unsigned b = 0; b < blocks; b++)
            pack_block((uint32_t *)to + (size_t)(row / 8 * blocks + b) * 2 * bytes, from + (size_t)(row * blocks + b) * bytes, row % 8, type);
}

/* The parts of a GGUF this needs. */
struct tensor { uint64_t offset, dim[4]; uint32_t type, dims; };
struct place { uint64_t offset, bytes, field; bool expert; }; /* a tensor's data, and where the header says so */
struct gguf {
    const uint8_t *data;
    uint64_t size, at, base, alignment, places;
    bool bad;
    struct place *place;
    struct tensor embedding, part[VY_EXPERT_LAYERS][3];
};

static uint64_t take(struct gguf *g, unsigned n) {
    uint64_t v = 0;
    if (g->bad || g->size - g->at < n) { g->bad = true; return 0; }
    memcpy(&v, g->data + g->at, n);
    g->at += n;
    return v;
}

static const char *text(struct gguf *g, uint64_t *n) {
    *n = take(g, 8);
    if (g->bad || g->size - g->at < *n) { g->bad = true; *n = 0; return ""; }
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
        if (type == 8) while (n-- && !g->bad) skip(g, type);
        else if (type < 13 && type != 9 && n <= (g->size - g->at) / size[type]) g->at += n * size[type];
        else g->bad = true;
    } else if (type < 13) take(g, size[type]);
    else g->bad = true;
}

static bool parse(struct gguf *g) {
    uint32_t alignment = 32;
    if (take(g, 4) != 0x46554747u) return false;
    take(g, 4);
    uint64_t tensors = take(g, 8), keys = take(g, 8), n;
    while (keys-- && !g->bad) {
        const char *key = text(g, &n);
        const uint32_t type = (uint32_t)take(g, 4);
        if (n == 17 && !memcmp(key, "general.alignment", 17) && type == 4) alignment = (uint32_t)take(g, 4);
        else skip(g, type);
    }
    if (g->bad || tensors > g->size / 32 || !(g->place = calloc(tensors + 1, sizeof *g->place))) return false;
    while (tensors-- && !g->bad) {
        static const char *parts[] = {"gate", "up", "down"};
        char name[64], want[64];
        const char *s = text(g, &n);
        struct tensor t = {0};
        snprintf(name, sizeof name, "%.*s", (int)(n < 63 ? n : 63), s);
        t.dims = (uint32_t)take(g, 4);
        if (t.dims > 4) return false;
        for (uint32_t i = 0; i < t.dims; i++) t.dim[i] = take(g, 8);
        t.type = (uint32_t)take(g, 4);
        struct place *here = &g->place[g->places++];
        here->field = g->at;
        here->offset = t.offset = take(g, 8);
        if (!strcmp(name, "token_embd.weight")) g->embedding = t;
        unsigned layer;
        if (sscanf(name, "blk.%u.", &layer) != 1 || layer >= VY_EXPERT_LAYERS) continue;
        for (int i = 0; i < 3; i++) {
            snprintf(want, sizeof want, "blk.%u.ffn_%s_exps.weight", layer, parts[i]);
            if (!strcmp(name, want)) g->part[layer][i] = t, here->expert = true;
        }
    }
    if (!alignment) return false;
    g->alignment = alignment;
    g->base = (g->at + alignment - 1) / alignment * alignment;
    return !g->bad;
}

struct output { const char *folder; int fd; uint64_t at; bool ok; };

static void put(struct output *o, const void *data, uint64_t bytes) {
    const uint8_t *p = data;
    while (o->ok && bytes) {
        const uint64_t in = o->at % VY_EXPERT_PIECE, n = VY_EXPERT_PIECE - in < bytes ? VY_EXPERT_PIECE - in : bytes;
        if (o->fd < 0) {
            char name[1024];
            snprintf(name, sizeof name, "%s/part-%03d", o->folder, (int)(o->at / VY_EXPERT_PIECE));
            o->fd = open(name, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        const ssize_t done = o->fd < 0 ? -1 : write(o->fd, p, (size_t)n);
        if (done <= 0) { printf("FAIL writing to %s: %s\n", o->folder, strerror(errno)); o->ok = false; return; }
        p += done, bytes -= (uint64_t)done, o->at += (uint64_t)done;
        if (o->at % VY_EXPERT_PIECE == 0) { o->ok = !close(o->fd); o->fd = -1; }
    }
}

static int by_offset(const void *a, const void *b) {
    const uint64_t x = ((const struct place *)a)->offset, y = ((const struct place *)b)->offset;
    return (x > y) - (x < y);
}

/* Everything but the experts, as a GGUF of its own: the header is the same, but
 * says that the experts' data comes after the end of the file. Returns its size. */
static uint64_t put_rest(struct gguf *g, const char *folder) {
    char name[1024];
    uint8_t *header = malloc(g->base);
    uint64_t at = 0;
    snprintf(name, sizeof name, "%s/model.gguf", folder);
    FILE *f = fopen(name, "wb");
    bool ok = f && header;
    qsort(g->place, g->places, sizeof *g->place, by_offset);
    for (uint64_t i = 0; i < g->places; i++)
        g->place[i].bytes = (i + 1 < g->places ? g->place[i + 1].offset : g->size - g->base) - g->place[i].offset;
    if (ok) memcpy(header, g->data, g->base);
    if (ok) ok = fwrite(header, 1, g->base, f) == g->base;
    for (int expert = 0; ok && expert < 2; expert++) {
        for (uint64_t i = 0; ok && i < g->places; i++) {
            const struct place *t = &g->place[i];
            if (t->expert != (expert != 0)) continue;
            memcpy(header + t->field, &at, 8);
            if (!expert) ok = fwrite(g->data + g->base + t->offset, 1, t->bytes, f) == t->bytes;
            at += t->bytes;
            for (; ok && at % g->alignment; at++) if (!expert) ok = fputc(0, f) != EOF;
        }
        if (expert) break;
        for (; ok && (g->base + at) % VY_EXPERT_ALIGN; at++) ok = fputc(0, f) != EOF;
        at = (at + g->alignment - 1) / g->alignment * g->alignment;
    }
    const uint64_t bytes = ok ? (uint64_t)ftello(f) : 0;
    if (ok) ok = !fseeko(f, 0, SEEK_SET) && fwrite(header, 1, g->base, f) == g->base;
    if (f && fclose(f)) ok = false;
    free(header);
    if (!ok) printf("FAIL writing %s\n", name);
    return ok ? bytes : 0;
}

struct work { const struct gguf *g; const struct vy_expert_layer *layer; const struct tensor *part; uint8_t *out; atomic_uint next; };

static void *work_main(void *arg) {
    struct work *w = arg;
    const struct vy_expert_layer *l = w->layer;
    for (uint32_t place; (place = atomic_fetch_add(&w->next, 1)) < VY_EXPERTS;) {
        uint8_t *to = w->out + (size_t)place * l->record;
        memset(to, 0, l->record);
        for (int i = 0; i < 3; i++) {
            const struct tensor *t = &w->part[i];
            pack_rows(to, w->g->data + w->g->base + t->offset + (uint64_t)l->order[place] * l->bytes[i], t->type, (unsigned)t->dim[1], (unsigned)t->dim[0] / 256);
            to += l->bytes[i];
        }
    }
    return NULL;
}

static const float *sort_use;
static int by_use(const void *a, const void *b) {
    const uint16_t x = *(const uint16_t *)a, y = *(const uint16_t *)b;
    return sort_use[x] != sort_use[y] ? (sort_use[x] < sort_use[y]) - (sort_use[x] > sort_use[y]) : (x > y) - (x < y);
}

int vy_experts_pack(const char *model, const char *counts, const char *folder) {
    static struct vy_expert_header head;
    static struct gguf g;
    static const uint8_t zeros[VY_EXPERT_ALIGN];
    struct stat st;
    const int fd = open(model, O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) { printf("FAIL opening %s\n", model); return 1; }
    memset(&g, 0, sizeof g);
    g.data = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    g.size = (uint64_t)st.st_size;
    if (g.data == MAP_FAILED || !parse(&g)) { printf("FAIL %s is not a GGUF this can read\n", model); return 1; }
    FILE *f = counts ? fopen(counts, "r") : NULL;
    if (counts && !f) { printf("FAIL opening %s\n", counts); return 1; }

    memset(&head, 0, sizeof head);
    memcpy(head.magic, "NXEXPRT1", 8);
    head.header_bytes = sizeof head;
    head.model_bytes = g.size;
    uint64_t at = (sizeof head + VY_EXPERT_ALIGN - 1) / VY_EXPERT_ALIGN * VY_EXPERT_ALIGN;
    const struct tensor *e = &g.embedding;
    static const struct { uint32_t type, block, bytes; } plain[] = {{0, 1, 4}, {1, 1, 2}, {30, 1, 2}, {8, 32, 34}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210}, {20, 32, 18}};
    for (unsigned i = 0; i < sizeof plain / sizeof *plain; i++)
        if (e->dims == 2 && e->type == plain[i].type) head.embedding_row = (uint32_t)(e->dim[0] / plain[i].block * plain[i].bytes);
    if (!head.embedding_row) { printf("FAIL no token embeddings of a type this can read\n"); return 1; }
    head.embedding = at, head.embedding_type = e->type, head.embedding_rows = (uint32_t)e->dim[1];
    const uint64_t rows = (uint64_t)head.embedding_row * head.embedding_rows;
    at = (at + rows + VY_EXPERT_ALIGN - 1) / VY_EXPERT_ALIGN * VY_EXPERT_ALIGN;
    for (; head.layers < VY_EXPERT_LAYERS && g.part[head.layers][0].dims; head.layers++) {
        struct vy_expert_layer *l = &head.layer[head.layers];
        double sum = 0, use[VY_EXPERTS];
        for (int i = 0; i < 3; i++) {
            const struct tensor *t = &g.part[head.layers][i];
            const uint32_t block = vy_expert_block(t->type);
            if (t->dims != 3 || t->dim[2] != VY_EXPERTS || t->dim[0] % 256 || t->dim[1] % 8 || !block) {
                printf("FAIL layer %u has experts of type %u, which the paged kernels do not read\n", head.layers, t->type);
                return 1;
            }
            l->type[i] = t->type;
            l->bytes[i] = (uint32_t)(t->dim[0] / 256 * t->dim[1] * block);
            l->record += l->bytes[i];
            if (g.base + t->offset + (uint64_t)VY_EXPERTS * l->bytes[i] > g.size) { printf("FAIL the file is incomplete\n"); return 1; }
        }
        l->record = (l->record + VY_EXPERT_ALIGN - 1) / VY_EXPERT_ALIGN * VY_EXPERT_ALIGN;
        l->offset = at;
        at += (uint64_t)VY_EXPERTS * l->record;
        bool known = f != NULL;
        for (int i = 0; i < VY_EXPERTS; i++) {
            use[i] = 1;
            if (known && fscanf(f, "%lf", &use[i]) != 1) use[i] = 1, known = false; /* a draft layer has no counts */
            sum += use[i];
        }
        for (int i = 0; i < VY_EXPERTS; i++) l->use[i] = (float)(8 * use[i] / sum), l->order[i] = (uint16_t)i;
        sort_use = l->use;
        qsort(l->order, VY_EXPERTS, sizeof *l->order, by_use);
    }
    if (f) fclose(f);
    if (!head.layers) { printf("FAIL the model has no experts\n"); return 1; }
    if (mkdir(folder, 0755) && errno != EEXIST) { printf("FAIL making %s\n", folder); return 1; }

    const uint64_t rest = put_rest(&g, folder);
    if (!rest || rest % VY_EXPERT_ALIGN) return 1;
    head.rest = (uint32_t)(rest / VY_EXPERT_ALIGN);
    printf("model.gguf: %.2f GiB, everything but the experts\n", rest / 1073741824.0);

    struct output o = {.folder = folder, .fd = -1, .ok = true};
    put(&o, &head, sizeof head);
    put(&o, zeros, head.embedding - o.at);
    put(&o, g.data + g.base + e->offset, rows);
    put(&o, zeros, head.layer[0].offset - o.at);
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    for (uint32_t l = 0; o.ok && l < head.layers; l++) {
        const struct vy_expert_layer *layer = &head.layer[l];
        const uint64_t bytes = (uint64_t)VY_EXPERTS * layer->record;
        struct work w = {.g = &g, .layer = layer, .part = g.part[l], .out = malloc(bytes)};
        pthread_t t[64];
        int n = 0;
        if (!w.out) { printf("FAIL out of memory\n"); return 1; }
        while (n < 64 && n < cores - 1 && !pthread_create(&t[n], NULL, work_main, &w)) n++;
        work_main(&w);
        while (n) pthread_join(t[--n], NULL);
        put(&o, w.out, bytes);
        free(w.out);
        for (int i = 0; i < 3; i++) {
            const uint64_t from = (g.base + g.part[l][i].offset) / 4096 * 4096;
            madvise((void *)(g.data + from), (size_t)VY_EXPERTS * layer->bytes[i], MADV_DONTNEED);
        }
        printf("layer %2u: types %2u %2u %2u, %4u KiB an expert\n", l, layer->type[0], layer->type[1], layer->type[2], layer->record >> 10);
        fflush(stdout);
    }
    if (o.fd >= 0 && close(o.fd)) o.ok = false;
    munmap((void *)g.data, (size_t)g.size);
    free(g.place);
    close(fd);
    if (o.ok) printf("%s: %.2f GiB in %d pieces\n", folder, o.at / 1073741824.0, (int)((o.at + VY_EXPERT_PIECE - 1) / VY_EXPERT_PIECE));
    return o.ok ? 0 : 1;
}

int vy_table_pack(const char *table, const char *folder) {
    enum { CHUNK = 16 << 20 };
    static const char name[] = "per_layer_token_embd.weight";
    FILE *f = fopen(table, "rb");
    if (!f) { printf("FAIL opening %s\n", table); return 1; }
    uint8_t *chunk = malloc(CHUNK);
    size_t n = chunk ? fread(chunk, 1, CHUNK, f) : 0;
    bool found = false;
    if (n > sizeof name && !memcmp(chunk, "GGUF", 4))
        for (size_t i = 0; !found && i + sizeof name <= n; i++) found = !memcmp(chunk + i, name, sizeof name - 1);
    struct output o = {.folder = folder, .fd = -1, .ok = found};
    if (!found) printf("FAIL %s is not a GGUF with n-grams\n", table);
    else if (mkdir(folder, 0755) && errno != EEXIST) { printf("FAIL making %s\n", folder); o.ok = false; }
    for (; o.ok && n; n = fread(chunk, 1, CHUNK, f)) put(&o, chunk, n);
    if (ferror(f)) { printf("FAIL reading %s\n", table); o.ok = false; }
    if (o.fd >= 0 && close(o.fd)) o.ok = false;
    fclose(f);
    free(chunk);
    if (o.ok) printf("%s: %.2f GiB in %d pieces\n", folder, o.at / 1073741824.0, (int)((o.at + VY_EXPERT_PIECE - 1) / VY_EXPERT_PIECE));
    return o.ok ? 0 : 1;
}
