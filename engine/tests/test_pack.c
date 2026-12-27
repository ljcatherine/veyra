/* Checks vy_pack.c with small models made of random weights: whatever the pieces a file comes in, and wherever it
 * stops and goes on, the pack is the same; it has every weight of the file; and what cannot be read is refused.
 *
 *   test_pack             all of it, in a temporary folder
 *   test_pack write FILE  the first model, for other packers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
/* Pieces of 1 MiB instead of 512, so that a small model has many. */
#define VY_EXPERT_PIECE VY_EXPERT_PIECE_AS_SHIPPED
#include "vy_experts.h"
#undef VY_EXPERT_PIECE
#define VY_EXPERT_PIECE (1ull << 20)
/* As on the PS5: a file that is made larger holds anything there. */
#include "vy_files.h"
#include <string.h>
static bool size_with_leftovers(struct vy_file *f, uint64_t bytes) {
    uint8_t old[4096];
    memset(old, 0xee, sizeof old);
    for (uint64_t at = 0; at < bytes; at += sizeof old)
        if (!vy_file_write(f, old, bytes - at < sizeof old ? bytes - at : sizeof old, at)) return false;
    return vy_file_size(f, bytes);
}
#define vy_file_size size_with_leftovers
#include "vy_pack.c"
#include "q36_quant.h"

#include <dirent.h>
#include <math.h>

#define CHECK(ok) do { if (!(ok)) { printf("FAIL line %d: %s\n", __LINE__, #ok); exit(1); } } while (0)

static uint64_t state = 88172645463325252ull;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }
static double hundred(void) { return (double)(next() % 10000) / 100; }

/* ------------------------------------------------------------- models */

enum { WIDE = 512, ROWS = 16, WORDS = 96, EXPERT = WIDE * ROWS };
struct mem { uint8_t *p; size_t n, room; };
static void add(struct mem *m, const void *data, size_t n) {
    if (m->n + n > m->room) CHECK((m->p = realloc(m->p, m->room = 2 * (m->n + n))) != NULL);
    if (data) memcpy(m->p + m->n, data, n);
    else if (n) memset(m->p + m->n, 0, n);
    m->n += n;
}
static void add32(struct mem *m, uint32_t v) { add(m, &v, 4); }
static void add64(struct mem *m, uint64_t v) { add(m, &v, 8); }
static void adds(struct mem *m, const char *s) { add64(m, strlen(s)), add(m, s, strlen(s)); }

struct item { char name[64]; uint32_t type, dims; uint64_t dim[3], at, bytes; };
struct model { struct mem file; struct item item[200]; int items; uint64_t base; };

static void item(struct model *m, const char *name, uint32_t type, uint64_t a, uint64_t b, uint64_t c) {
    struct item *t = &m->item[m->items++];
    *t = (struct item){.type = type, .dims = c ? 3 : b ? 2 : 1, .dim = {a, b, c}, .bytes = type_bytes(type, a * (b ? b : 1) * (c ? c : 1))};
    snprintf(t->name, sizeof t->name, "%s", name);
    CHECK(t->bytes);
}

static void experts(struct model *m, int layer, uint32_t gate, uint32_t up, uint32_t down) {
    static const char *parts[] = {"up", "gate", "down"}; /* another order than in a pack */
    const uint32_t type[] = {up, gate, down};
    char name[64];
    snprintf(name, sizeof name, "blk.%d.attn_norm.weight", layer), item(m, name, F32, WIDE, 0, 0);
    for (int i = 0; i < 3; i++) snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", layer, parts[i]), item(m, name, type[i], WIDE, ROWS, VY_EXPERTS);
}

/* The header and random data. The scales of types that change on the way are numbers a model could have. */
static void finish(struct model *m, uint32_t drafts, const char *arch) {
    struct mem *f = &m->file;
    uint64_t at = 0;
    add32(f, 0x46554747), add32(f, 3), add64(f, (uint64_t)m->items), add64(f, 4);
    adds(f, "general.architecture"), add32(f, 8), adds(f, arch);
    adds(f, "tokenizer.ggml.tokens"), add32(f, 9), add32(f, 8), add64(f, 3), adds(f, "a"), adds(f, "bc"), adds(f, "def");
    adds(f, "qwen4exp.nextn_predict_layers"), add32(f, 4), add32(f, drafts);
    adds(f, "general.alignment"), add32(f, 4), add32(f, 64);
    for (int i = 0; i < m->items; i++) {
        struct item *t = &m->item[i];
        adds(f, t->name), add32(f, t->dims);
        for (uint32_t d = 0; d < t->dims; d++) add64(f, t->dim[d]);
        add32(f, t->type), add64(f, t->at = at);
        at = (at + t->bytes + 63) / 64 * 64;
    }
    add(f, NULL, (64 - f->n % 64) % 64);
    m->base = f->n;
    for (int i = 0; i < m->items; i++) {
        const struct item *t = &m->item[i];
        const size_t block = t->type == Q4_0 ? 18 : t->type == Q8_0 ? 34 : 50;
        add(f, NULL, m->base + t->at - f->n);
        const size_t start = f->n;
        add(f, NULL, t->bytes);
        for (size_t k = start; k < f->n; k += 8) { const uint64_t r = next(); memcpy(f->p + k, &r, least(8, f->n - k)); }
        if (t->type == Q4_0 || t->type == IQ1_S || (t->type == Q8_0 && t->dims == 3)) for (size_t k = start; k < f->n; k += block) {
            const uint16_t half = (uint16_t)float_to_half((float)(0.001 + hundred() * 1e-4) * (next() % 2 ? 1 : -1));
            memcpy(f->p + k, &half, 2);
        }
    }
}

/* What the packer of Veyra 1.1 could read. */
static void first_model(struct model *m) {
    static const uint32_t type[] = {12, 13, 14, 16, 17, 18, 21, 22, 23, 29};
    item(m, "token_embd.weight", Q8_0, WIDE, WORDS, 0);
    for (int l = 0; l < 10; l++) experts(m, l, type[l], type[(l + 3) % 10], type[(l + 7) % 10]);
    item(m, "output_norm.weight", F32, WIDE + 3, 0, 0);
    item(m, "output.weight", 14, WIDE, WORDS, 0);
    finish(m, 0, "qwen4exp");
}

/* Types that came later, types that change, n-grams inside, and a draft layer. */
static void second_model(struct model *m) {
    item(m, "output.weight", Q4_0, WIDE, WORDS + 3, 0);
    item(m, "per_layer_token_embd.weight", Q8_0, 128, 20011, 0);
    item(m, "token_embd.weight", Q4_0, WIDE, 7 * WORDS, 0);
    experts(m, 0, Q2_K, Q3_K, Q2_0);
    experts(m, 1, IQ1_S, 29, IQ1_S);
    experts(m, 2, 18, Q2_0, Q2_K);
    experts(m, 3, Q4_0, Q8_0, 18);
    item(m, "output_norm.weight", F32, WIDE, 0, 0);
    finish(m, 1, "qwen4exp");
}

/* -------------------------------------------------------------- files */

static struct mem read_all(const char *name) {
    struct mem m = {0};
    FILE *f = fopen(name, "rb");
    if (!f) { printf("FAIL cannot open %s\n", name); exit(1); }
    char some[65536];
    for (size_t n; (n = fread(some, 1, sizeof some, f)) > 0;) add(&m, some, n);
    fclose(f);
    return m;
}

/* The pieces of a folder as one. */
static struct mem pieces(const char *folder) {
    struct mem all = {0};
    char name[NAME + 16];
    for (int i = 0; snprintf(name, sizeof name, "%s/part-%03d", folder, i), there(name); i++) {
        struct mem one = read_all(name);
        CHECK(one.n <= VY_EXPERT_PIECE && all.n == (size_t)i * VY_EXPERT_PIECE);
        add(&all, one.p, one.n);
        free(one.p);
    }
    return all;
}

static int files_in(const char *folder) {
    DIR *d = opendir(folder);
    int n = 0;
    if (!d) return -1;
    for (struct dirent *e; (e = readdir(d));) n += e->d_name[0] != '.';
    closedir(d);
    return n;
}

static void gone(const char *folder) {
    DIR *d = opendir(folder);
    char name[NAME + 300];
    if (!d) return;
    for (struct dirent *e; (e = readdir(d));) {
        snprintf(name, sizeof name, "%s/%s", folder, e->d_name);
        if (e->d_name[0] != '.') CHECK(!unlink(name));
    }
    closedir(d);
    CHECK(!rmdir(folder));
}

static void hex(const uint8_t in[32], char out[65]) { for (int i = 0; i < 32; i++) snprintf(out + 2 * i, 3, "%02x", in[i]); }
static const char *hash_of(const void *data, size_t n) {
    static char text[4][65];
    static int turn;
    struct vy_sha256 s;
    uint8_t is[32];
    vy_sha256_init(&s);
    vy_sha256_add(&s, data, n);
    vy_sha256_end(s, is);
    hex(is, text[turn = (turn + 1) % 4]);
    return text[turn];
}

/* Whether a is b. Frees a. */
static bool same(struct mem a, struct mem b) {
    const bool is = a.n == b.n && !memcmp(a.p, b.p, a.n);
    if (!is) printf("%zu and %zu bytes\n", a.n, b.n);
    free(a.p);
    return is;
}

/* ------------------------------------------------------------- checks */

static void check_hash(void) {
    static uint8_t many[1000000];
    memset(many, 'a', sizeof many);
    CHECK(!strcmp(hash_of("", 0), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK(!strcmp(hash_of("abc", 3), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK(!strcmp(hash_of(many, sizeof many), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    const char *whole = hash_of(many, 5000);
    struct vy_sha256 s;
    uint8_t is[32];
    char text[65];
    vy_sha256_init(&s);
    for (size_t at = 0; at < 5000;) { const size_t n = least(next() % 200, 5000 - at); vy_sha256_add(&s, many + at, n); at += n; }
    vy_sha256_end(s, is);
    hex(is, text);
    CHECK(!strcmp(text, whole));
}

/* Gives a file in pieces of any size, and so many times ends without a word before the end, as a console that is
 * switched off does. */
static void give(const struct model *m, const char *path, enum vy_pack_kind kind, bool table, int threads, int stops) {
    char why[VY_PACK_WHY] = "";
    const struct vy_pack_how how = {.kind = kind, .file_bytes = m->file.n, .tag = "the file", .table = table, .threads = threads, .layers = stops % 2};
    uint64_t kept = 0;
    for (;; stops--) {
        struct vy_pack *t = vy_pack_open(path, &how, why);
        if (!t) { printf("FAIL %s\n", why); exit(1); }
        uint64_t at = vy_pack_done(t);
        CHECK(at == kept);
        const uint64_t until = stops > 0 ? at + next() % (m->file.n - at) : m->file.n;
        while (at < until) {
            const size_t n = least(next() % (next() % 4 ? 300000 : 40) + 1, until - at);
            if (!vy_pack_bytes(t, m->file.p + at, n)) { printf("FAIL %s\n", vy_pack_why(t)); exit(1); }
            at += n;
            if (next() % 16 == 0) { CHECK(vy_pack_keep(t)); kept = vy_pack_kept(t); CHECK(kept <= vy_pack_done(t)); }
        }
        uint8_t is[32];
        char text[65], name[NAME];
        if (stops > 0) {
            CHECK(!vy_pack_hash(t, is) && vy_pack_close(t, VY_PACK_LATER));
            snprintf(name, sizeof name, kind == VY_PACK_FILE ? "%s" : kind == VY_PACK_PIECES ? "%s/part-000" : "%s/model.gguf", path);
            CHECK(!there(name)); /* nothing takes it for a whole one */
            continue;
        }
        CHECK(vy_pack_done(t) == m->file.n && vy_pack_hash(t, is));
        hex(is, text);
        CHECK(!strcmp(text, hash_of(m->file.p, m->file.n)));
        CHECK(vy_pack_close(t, VY_PACK_READY));
        return;
    }
}

static void save(const struct model *m, const char *name) {
    FILE *f = fopen(name, "wb");
    CHECK(f && fwrite(m->file.p, 1, m->file.n, f) == m->file.n && !fclose(f));
}

static bool quiet(void *arg, uint64_t done, uint64_t all) { (void)arg; return done <= all; }

/* The weights as the file has them. */
static void weights_of(uint32_t type, const uint8_t *from, float *out, uint32_t n) {
    for (uint32_t i = 0; type == Q4_0 && i < n; i++) out[i] = half_to_float(rd16(from + i / 32 * 18)) * (float)((from[i / 32 * 18 + 2 + i % 16] >> (i % 32 < 16 ? 0 : 4) & 15) - 8);
    for (uint32_t i = 0; type == Q2_0 && i < n; i++) out[i] = half_to_float(rd16(from + i / 64 * 18)) * (float)((from[i / 64 * 18 + 2 + i % 64 / 4] >> 2 * (i % 4) & 3) - 1);
    if (type != Q4_0 && type != Q2_0) CHECK(q36_quant_dequantize(type, from, out, n));
}

/* One expert's part as the kernels get it, back in the order of the file. False for layouts only the kernels' own test
 * reads (vy_kernels.inc). */
static bool unpack(const uint8_t *record, uint32_t type, float *out) {
    const unsigned bytes = vy_expert_block(type), blocks = WIDE / 256;
    if (type > Q6_K && type != IQ1_M && type != Q2_0) return false;
    for (unsigned row = 0; row < ROWS; row++) for (unsigned b = 0; b < blocks; b++) {
        const uint32_t *from = (const uint32_t *)record + (size_t)(row / 8 * blocks + b) * 2 * bytes;
        const unsigned r = row % 8;
        uint8_t w[256];
        if (type == Q2_0) {
            for (unsigned s = 0; s < 4; s++) {
                memcpy(w + 18 * s, (const uint8_t *)(from + 8 * (s / 2) + r) + 2 * (s % 2), 2);
                for (unsigned j = 0; j < 4; j++) memcpy(w + 18 * s + 2 + 4 * j, from + 8 * (2 + 4 * s + j) + r, 4);
            }
        } else if (type == IQ1_M) {
            memcpy(w, from + 8 * r, 32);
            memcpy(w + 32, from + 64 + 4 * r, 16);
            const uint32_t low = from[96 + r], high = rd16((const uint8_t *)(from + 104) + 2 * r), d = rd16((const uint8_t *)(from + 108) + 2 * r);
            const uint32_t sc[4] = {low & 0xfff, low >> 12 & 0xfff, low >> 24 | (high & 15) << 8, high >> 4};
            for (int k = 0; k < 4; k++) { const uint16_t v = (uint16_t)(sc[k] | (d >> 4 * k & 15) << 12); memcpy(w + 48 + 2 * k, &v, 2); }
        } else {
            for (unsigned j = 0; j < bytes / 4; j++) memcpy(w + 4 * j, from + 8 * j + r, 4);
            memcpy(w + bytes / 4 * 4, (const uint8_t *)(from + 8 * (bytes / 4)) + 2 * r, bytes % 4);
        }
        weights_of(type, w, out + row * WIDE + b * 256, 256);
    }
    return true;
}

static bool equal(const float *a, const float *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) if (a[i] != b[i] && !(isnan(a[i]) && isnan(b[i]))) return false;
    return true;
}

/* Every weight of the file is in the pack. */
static void check_weights(const struct model *m, struct mem parts, struct mem rest, const char *table) {
    static float a[WIDE * WORDS * 8], b[WIDE * WORDS * 8];
    const struct vy_expert_header *head = (const struct vy_expert_header *)parts.p;
    struct gguf g = {.data = rest.p, .size = rest.n};
    double worst = 0, worst8 = 0;
    CHECK(parse(&g) == 1 && g.base == m->base && (int)g.places == m->items && head->rest * 4096ull == rest.n && head->model_bytes == m->file.n);
    for (int i = 0; i < m->items; i++) {
        const struct item *t = &m->item[i];
        const uint8_t *from = m->file.p + m->base + t->at;
        const struct place *p = &g.place[i];
        uint32_t l, k;
        if (p->expert) {
            CHECK(g.base + p->offset >= rest.n);
            part_at(&g, p->offset, &l, &k);
            const struct vy_expert_layer *e = &head->layer[l];
            const uint64_t in = k == 0 ? 0 : k == 1 ? e->bytes[0] : (uint64_t)e->bytes[0] + e->bytes[1];
            CHECK(p->type == e->type[k] && e->type[k] == stored_type(t->type, g.drafts && l + 1 == head->layers));
            for (int place = 0; place < VY_EXPERTS; place += 5) {
                if (!unpack(parts.p + e->offset + (uint64_t)place * e->record + in, e->type[k], b)) break;
                weights_of(t->type, from + t->bytes / VY_EXPERTS * e->order[place], a, EXPERT);
                if (t->type != Q4_0 && t->type != Q8_0) { CHECK(equal(a, b, EXPERT)); continue; }
                for (uint32_t w = 0; w < EXPERT; w += 256) {
                    float most = 0, off = 0;
                    for (uint32_t j = w; j < w + 256; j++) most = fmaxf(most, fabsf(a[j])), off = fmaxf(off, fabsf(a[j] - b[j]));
                    double *so_far = t->type == Q8_0 ? &worst8 : &worst;
                    *so_far = fmax(*so_far, off / most);
                }
            }
        } else if (p->table) {
            CHECK(g.base + p->offset >= rest.n);
            struct mem own = pieces(table);
            struct gguf alone = {.data = own.p, .size = own.n};
            CHECK(parse(&alone) == 1 && alone.base == 4096 && alone.table.type == t->type && alone.table.dim[0] == t->dim[0] && alone.table.dim[1] == t->dim[1]);
            CHECK(own.n == 4096 + t->bytes && !memcmp(own.p + 4096, from, t->bytes));
            free(alone.place);
            free(own.p);
        } else {
            const bool wider = t->type == Q4_0, embedding = !strcmp(t->name, "token_embd.weight");
            const uint8_t *is = rest.p + g.base + p->offset;
            const uint32_t type = wider ? Q8_0 : t->type;
            const uint64_t bytes = wider ? t->bytes / 18 * 34 : t->bytes;
            CHECK(p->type == type && g.base + p->offset + bytes <= rest.n && p->weights <= sizeof a / sizeof *a);
            if (!wider) CHECK(!memcmp(is, from, bytes));
            else {
                weights_of(Q4_0, from, a, (uint32_t)p->weights);
                weights_of(Q8_0, is, b, (uint32_t)p->weights);
                CHECK(equal(a, b, (uint32_t)p->weights));
            }
            if (embedding) CHECK(head->embedding_type == type && head->embedding_rows == t->dim[1] && !memcmp(parts.p + head->embedding, is, bytes));
        }
    }
    free(g.place);
    CHECK(worst < 0.01 && worst8 < 0.02);
    if (worst > 0) printf("as Q6_K, at most so much of a block's largest weight is lost: Q4_0 %.2f %%, Q8_0 %.2f %%\n", 100 * worst, 100 * worst8);
}

/* The model cannot be read, for this reason, and nothing of it stays. */
static void refused(struct model *m, const char *folder, enum vy_pack_kind kind, const char *because_of) {
    char why[VY_PACK_WHY] = "";
    struct vy_pack_about about;
    const int look = vy_pack_look(m->file.p, m->file.n, m->file.n, &about, why);
    CHECK(about.kind == kind);
    if (look >= 0 || !strstr(why, because_of)) { printf("FAIL %d, \"%s\" and not \"%s\"\n", look, why, because_of); exit(1); }
    const struct vy_pack_how how = {.kind = VY_PACK_EXPERTS, .file_bytes = m->file.n, .tag = "x"};
    struct vy_pack *t = vy_pack_open(folder, &how, why);
    CHECK(t && !vy_pack_bytes(t, m->file.p, m->file.n) && strstr(vy_pack_why(t), because_of) && !vy_pack_bytes(t, "", 1) && !vy_pack_close(t, VY_PACK_READY));
    vy_pack_forget(folder, VY_PACK_EXPERTS);
    CHECK(files_in(folder) < 0);
    free(m->file.p);
    memset(m, 0, sizeof *m);
}

int main(int argc, char **argv) {
    static struct model a, b, c;
    char folder[600], path[NAME], file[NAME], other[NAME], ngram[NAME], why[VY_PACK_WHY] = "";
    first_model(&a);
    second_model(&b);
    if (argc == 3 && !strcmp(argv[1], "write")) { save(&a, argv[2]); return 0; }
    check_hash();
    snprintf(folder, sizeof folder, "%s/veyra-test-pack-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    CHECK(mkdtemp(folder));

    /* The bytes the packer of 1.1 wrote. */
    snprintf(path, sizeof path, "%s/a", folder);
    snprintf(file, sizeof file, "%s/a.gguf", folder);
    snprintf(other, sizeof other, "%s/a/model.gguf", folder);
    save(&a, file);
    struct vy_pack_how how = {.kind = VY_PACK_EXPERTS, .threads = 3};
    if (!vy_pack_file(file, path, &how, quiet, NULL, why)) { printf("FAIL %s\n", why); return 1; }
    struct mem parts = pieces(path), rest = read_all(other);
    check_weights(&a, parts, rest, "");
    if (strcmp(hash_of(parts.p, parts.n), "1e4d04f7f66644255cf5489ddcdcf0187cc8660ddac8bf49a91f36735652072b") ||
        strcmp(hash_of(rest.p, rest.n), "ef7d768cf51afd9e6343487d1d30b4d7ca1c2ae18b4ea3137e0241a1ba00264c")) {
        printf("FAIL another pack than that of Veyra 1.1: %s %s\n", hash_of(parts.p, parts.n), hash_of(rest.p, rest.n));
        return 1;
    }
    CHECK(files_in(path) == (int)((parts.n + VY_EXPERT_PIECE - 1) / VY_EXPERT_PIECE) + 1);
    /* What is whole is not packed over, and not forgotten. */
    CHECK(!vy_pack_file(file, path, &how, quiet, NULL, why) && strstr(why, "is there already"));
    vy_pack_forget(path, VY_PACK_EXPERTS);
    CHECK(there(other));
    gone(path);
    for (int i = 0; i < 6; i++) {
        give(&a, path, VY_PACK_EXPERTS, false, i % 3, i);
        CHECK(same(pieces(path), parts) && same(read_all(other), rest));
        gone(path);
    }
    free(parts.p), free(rest.p);

    /* Counts from a file decide the order, and a draft layer goes without. */
    snprintf(path, sizeof path, "%s/b", folder);
    snprintf(ngram, sizeof ngram, "%s/b-ngram", folder);
    snprintf(other, sizeof other, "%s/counts", folder);
    FILE *f = fopen(other, "w");
    CHECK(f);
    for (int l = 0; l < 3; l++, fputc('\n', f)) for (int e = 0; e < VY_EXPERTS; e++) fprintf(f, "%d ", (e * 37 + l) % 256);
    fclose(f);
    how.counts = other;
    save(&b, file);
    CHECK(vy_pack_file(file, path, &how, quiet, NULL, why));
    parts = pieces(path);
    const struct vy_expert_header *head = (const struct vy_expert_header *)parts.p;
    CHECK((head->layer[1].order[0] * 37 + 1) % 256 == 255 && head->layer[1].use[head->layer[1].order[0]] == (float)(8 * 255.0 / (255 * 128)));
    CHECK(head->layer[3].order[0] == 0 && head->layer[3].use[9] == 8.0f / 256);
    free(parts.p);
    CHECK(files_in(ngram) < 0); /* not asked for */
    gone(path);

    /* The second model, with its n-grams. */
    snprintf(other, sizeof other, "%s/b/model.gguf", folder);
    how = (struct vy_pack_how){.kind = VY_PACK_EXPERTS, .table = true};
    CHECK(vy_pack_file(file, path, &how, NULL, NULL, why));
    parts = pieces(path), rest = read_all(other);
    struct mem table = pieces(ngram);
    check_weights(&b, parts, rest, ngram);
    gone(path);
    CHECK(vy_pack_file(file, path, &how, NULL, NULL, why) && same(pieces(ngram), table)); /* the n-grams are there already */
    gone(path);
    gone(ngram);
    for (int i = 0; i < 9; i++) {
        give(&b, path, VY_PACK_EXPERTS, true, i % 4, i);
        CHECK(same(pieces(path), parts) && same(read_all(other), rest) && same(pieces(ngram), table));
        gone(path);
        gone(ngram);
    }
    free(parts.p), free(rest.p), free(table.p);

    /* Layers whose experts do not follow each other in the file. */
    item(&c, "token_embd.weight", Q8_0, WIDE, WORDS, 0);
    for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) {
        char name[64];
        snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", l, k == 0 ? "up" : k == 1 ? "down" : "gate"), item(&c, name, l == 1 ? 14 : 18, WIDE, ROWS, VY_EXPERTS);
        if (l == 1) item(&c, k == 0 ? "a" : k == 1 ? "b" : "c", F32, WIDE, 0, 0);
    }
    experts(&c, 3, 14, 18, 14);
    finish(&c, 0, "qwen4exp");
    save(&c, file);
    how = (struct vy_pack_how){.kind = VY_PACK_EXPERTS};
    snprintf(path, sizeof path, "%s/c", folder);
    snprintf(other, sizeof other, "%s/c/model.gguf", folder);
    CHECK(vy_pack_file(file, path, &how, NULL, NULL, why));
    parts = pieces(path), rest = read_all(other);
    check_weights(&c, parts, rest, "");
    gone(path);
    for (int i = 0; i < 4; i++) {
        give(&c, path, VY_PACK_EXPERTS, false, i, i);
        CHECK(same(pieces(path), parts) && same(read_all(other), rest));
        gone(path);
    }
    free(parts.p), free(rest.p), free(c.file.p);
    memset(&c, 0, sizeof c);
    snprintf(path, sizeof path, "%s/b", folder);
    save(&b, file);

    /* Another file under the same name starts anew, and forgetting leaves nothing. */
    how = (struct vy_pack_how){.kind = VY_PACK_EXPERTS, .file_bytes = b.file.n, .tag = "one", .table = true};
    struct vy_pack *t = vy_pack_open(path, &how, why);
    CHECK(t && vy_pack_bytes(t, b.file.p, b.file.n / 2) && vy_pack_keep(t));
    const uint64_t done = vy_pack_done(t);
    CHECK(done > b.file.n / 3 && vy_pack_close(t, VY_PACK_LATER));
    t = vy_pack_open(path, &how, why);
    CHECK(t && vy_pack_done(t) == done && vy_pack_close(t, VY_PACK_LATER));
    how.tag = "two";
    t = vy_pack_open(path, &how, why);
    CHECK(t && vy_pack_done(t) == 0 && vy_pack_bytes(t, b.file.p, b.file.n / 2) && vy_pack_keep(t) && !vy_pack_close(t, VY_PACK_READY));
    vy_pack_forget(path, VY_PACK_EXPERTS);
    CHECK(files_in(path) < 0 && files_in(ngram) < 0);

    /* Files that stay whole, and files in pieces. */
    snprintf(path, sizeof path, "%s/c.gguf", folder);
    snprintf(ngram, sizeof ngram, "%s/c-ngram", folder);
    for (int i = 0; i < 4; i++) {
        give(&b, path, VY_PACK_FILE, false, 0, i);
        CHECK(same(read_all(path), b.file));
        how = (struct vy_pack_how){.kind = VY_PACK_FILE, .file_bytes = b.file.n};
        CHECK(!vy_pack_open(path, &how, why) && strstr(why, "is there already"));
        unlink(path);
        CHECK(files_in(folder) == 2); /* the model and the counts */
        give(&b, ngram, VY_PACK_PIECES, false, 0, i);
        CHECK(same(pieces(ngram), b.file));
        gone(ngram);
    }

    /* What the start of a file tells. */
    struct vy_pack_about about;
    CHECK(vy_pack_look(b.file.p, b.base - 1, b.file.n, &about, why) == 0 && vy_pack_look(b.file.p, 100, b.file.n, &about, why) == 0);
    CHECK(vy_pack_look(b.file.p, b.base, b.file.n, &about, why) == 1 && about.layers == 4 && about.drafts && about.table && about.header == b.base && about.embeddings &&
          about.kind == VY_PACK_EXPERTS);
    CHECK(vy_pack_look(b.file.p, b.base, b.file.n - 1, &about, why) < 0 && strstr(why, "incomplete"));
    CHECK(vy_pack_look("GGML and more", 13, 100, &about, why) < 0 && about.kind == VY_PACK_FILE);

    /* What cannot be read is refused. */
    snprintf(path, sizeof path, "%s/bad", folder);
#define EMBEDDING item(&c, "token_embd.weight", Q8_0, WIDE, WORDS, 0)
    EMBEDDING, experts(&c, 0, 18, 18, Q4_0), experts(&c, 1, 18, 18, 18), finish(&c, 1, "qwen4exp");
    refused(&c, path, VY_PACK_EXPERTS, "Its experts are of type Q4_0");
    EMBEDDING, item(&c, "blk.0.ffn_gate_exps.weight", 18, WIDE, ROWS, 192), finish(&c, 0, "qwen4exp");
    refused(&c, path, VY_PACK_EXPERTS, "It has 192 experts a layer");
    EMBEDDING, experts(&c, 1, 18, 18, 18), finish(&c, 0, "qwen4exp");
    refused(&c, path, VY_PACK_EXPERTS, "It has no experts");
    EMBEDDING, experts(&c, 0, 18, 18, 18), experts(&c, 2, 18, 18, 18), finish(&c, 0, "qwen4exp");
    refused(&c, path, VY_PACK_EXPERTS, "Layer 1 lacks experts");
    EMBEDDING, experts(&c, 0, 18, 18, 18), finish(&c, 0, "llama");
    refused(&c, path, VY_PACK_FILE, "not a Qwen4 35B A3B but llama");
    EMBEDDING, experts(&c, 0, 18, 18, 18), item(&c, "output.weight", 40, WIDE, WORDS, 0), finish(&c, 0, "qwen4exp");
    refused(&c, path, VY_PACK_EXPERTS, "tensors of type NVFP4");
    item(&c, "per_layer_token_embd.weight", Q8_0, WIDE, WORDS, 0), finish(&c, 0, "qwen4exp");
    refused(&c, path, VY_PACK_PIECES, "no token embeddings");

    unlink(file);
    snprintf(other, sizeof other, "%s/counts", folder);
    unlink(other);
    CHECK(!rmdir(folder));
    printf("ok\n");
    return 0;
}
