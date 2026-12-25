/* Checks nx_experts.c: whatever is asked for, the slots hold those experts.
 *
 *   test_experts FOLDER            makes a small pack there, and asks at random
 *   test_experts FOLDER TRACE GIB  replays a routing trace on a real pack: rows
 *                                  of a layer and 8 experts, one byte each
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "nx_experts.h"

#define CHECK(ok) do { if (!(ok)) { printf("FAIL line %d: %s\n", __LINE__, #ok); return 1; } } while (0)

static uint64_t state = 88172645463325252ull;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }

static const char *folder;
static int piece[64];

/* The bytes of the pack at an offset, read the plain way. */
static bool plain(uint64_t at, void *to, uint32_t bytes) {
    for (uint32_t done = 0; done < bytes;) {
        const uint64_t in = (at + done) % NX_EXPERT_PIECE;
        const uint32_t n = NX_EXPERT_PIECE - in < bytes - done ? (uint32_t)(NX_EXPERT_PIECE - in) : bytes - done;
        const int i = (int)((at + done) / NX_EXPERT_PIECE);
        if (!piece[i]) {
            char name[1024];
            snprintf(name, sizeof name, "%s/part-%03d", folder, i);
            if ((piece[i] = open(name, O_RDONLY)) <= 0) return false;
        }
        if (pread(piece[i], (uint8_t *)to + done, n, (off_t)in) != (ssize_t)n) return false;
        done += n;
    }
    return true;
}

static bool holds(const struct nx_expert_header *h, uint32_t layer, uint32_t expert, const uint8_t *memory) {
    static uint8_t want[4 << 20];
    const struct nx_expert_layer *l = &h->layer[layer];
    uint32_t place = 0;
    while (l->order[place] != expert) place++;
    const uint32_t bytes = l->bytes[0] + l->bytes[1] + l->bytes[2];
    if (!plain(l->offset + (uint64_t)place * l->record, want, bytes)) { printf("cannot read expert %u of layer %u\n", expert, layer); return false; }
    uint32_t from = 0, wrong = 0, last = 0;
    for (uint32_t i = 0; i < bytes; i++) if (want[i] != memory[i] && (last = i, !wrong++)) from = i;
    if (wrong) printf("expert %u of layer %u, place %u at %llu: %u of %u bytes differ, from %u to %u\n", expert, layer, place,
                      (unsigned long long)(l->offset + (uint64_t)place * l->record), wrong, bytes, from, last);
    return !wrong;
}

/* A pack of five layers whose records cross the edge between two pieces. */
static int make(void) {
    static struct nx_expert_header h;
    static uint32_t data[65536];
    char name[1024];
    memcpy(h.magic, "NXEXPRT1", 8);
    h.header_bytes = sizeof h, h.layers = 5, h.model_bytes = 12345;
    h.embedding = (sizeof h + 4095) / 4096 * 4096, h.embedding_row = 4096, h.embedding_rows = 20000;
    uint64_t at = h.embedding + (uint64_t)h.embedding_row * h.embedding_rows;
    for (uint32_t i = 0; i < h.layers; i++) {
        struct nx_expert_layer *l = &h.layer[i];
        l->bytes[0] = l->bytes[1] = 200000 + 50000 * i, l->bytes[2] = 150000;
        l->record = (l->bytes[0] + l->bytes[1] + l->bytes[2] + 4095) / 4096 * 4096;
        l->offset = at, at += (uint64_t)NX_EXPERTS * l->record;
        double sum = 0;
        for (int e = 0; e < NX_EXPERTS; e++) l->order[e] = (uint16_t)((e * 37 + i) % NX_EXPERTS), sum += 1.0 / (e + 4);
        for (int e = 0; e < NX_EXPERTS; e++) l->use[l->order[e]] = (float)(8.0 / (e + 4) / sum);
    }
    CHECK(at > NX_EXPERT_PIECE);
    if (mkdir(folder, 0755)) { /* there already */ }
    int fd = -1;
    for (uint64_t done = 0; done < at; done += sizeof data) {
        if (done % NX_EXPERT_PIECE == 0) {
            if (fd >= 0) close(fd);
            snprintf(name, sizeof name, "%s/part-%03d", folder, (int)(done / NX_EXPERT_PIECE));
            CHECK((fd = open(name, O_WRONLY | O_CREAT | O_TRUNC, 0644)) >= 0);
        }
        for (size_t k = 0; k < sizeof data / 4; k++) data[k] = (uint32_t)next();
        if (!done) memcpy(data, &h, sizeof h);
        const size_t n = at - done < sizeof data ? (size_t)(at - done) : sizeof data;
        CHECK(write(fd, data, n) == (ssize_t)n);
    }
    close(fd);
    return 0;
}

static uint8_t *memory[NX_EXPERT_LAYERS], *spare[2];

static uint8_t *at_slot(struct nx_experts *x, uint32_t layer, uint32_t slot) {
    const uint32_t n = nx_experts_slots(x, layer), record = nx_experts_header(x)->layer[layer].record;
    return slot < n ? memory[layer] + (size_t)slot * record : spare[layer % 2] + (size_t)(slot - n) * record;
}

static struct nx_experts *start(uint32_t layers, uint64_t model_bytes, uint64_t budget, uint64_t *most) {
    struct nx_experts *x = nx_experts_open(folder, model_bytes);
    if (!x) return NULL;
    const struct nx_expert_header *h = nx_experts_header(x);
    uint64_t used = 0;
    *most = nx_experts_fit(x, layers, budget);
    for (uint32_t l = 0; l < layers; l++) used += (uint64_t)nx_experts_slots(x, l) * h->layer[l].record;
    if (!*most || used + 2 * *most > budget) { printf("FAIL %llu bytes of slots and 2 x %llu do not fit in %llu\n", (unsigned long long)used, (unsigned long long)*most, (unsigned long long)budget); return NULL; }
    printf("%.2f GiB of slots, 2 x %.0f MiB on the way\n", used / 1073741824.0, *most / 1048576.0);
    for (uint32_t l = 0; l < layers; l++) {
        if (posix_memalign((void **)&memory[l], 4096, (size_t)nx_experts_slots(x, l) * h->layer[l].record)) return NULL;
        nx_experts_place(x, l, memory[l]);
    }
    for (int i = 0; i < 2; i++) if (posix_memalign((void **)&spare[i], 4096, *most)) return NULL;
    nx_experts_spare(x, spare[0], spare[1], *most);
    return nx_experts_load(x) ? x : NULL;
}

/* What the GPU does: asks, waits, and only then uses the slots. It runs
 * behind the thread that announces its questions. */
struct step { uint32_t layer, tokens, at, number; };
enum { STEPS = 3000 };
static struct step step[STEPS];
static volatile uint32_t mail[NX_MAIL_WORDS], announced;
static struct nx_experts *served;
static int wrong;

static void *gpu_main(void *unused) {
    const struct nx_expert_header *h = nx_experts_header(served);
    uint64_t seed = 12345;
    for (uint32_t s = 0; s < STEPS; s++) {
        while (s >= __atomic_load_n(&announced, __ATOMIC_ACQUIRE)) __builtin_ia32_pause();
        const struct step q = step[s];
        const uint32_t tag = q.number << 16;
        const bool list = q.tokens <= NX_LIST_TOKENS;
        uint32_t id[8 * NX_LIST_TOKENS], uses[NX_EXPERTS] = {0};
        for (uint32_t i = 0; i < 8 * q.tokens; i++) {
            seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
            const uint32_t e = h->layer[q.layer].order[seed % (seed / 256 % 256 + 1)];
            uses[e]++;
            if (list) id[i] = e;
        }
        const uint32_t n = list ? 8 * q.tokens : NX_EXPERTS;
        for (uint32_t i = 0; i < n; i++) mail[q.at + i] = tag | (list ? id[i] : uses[i]);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t v;
            while (((v = mail[q.at + NX_LETTER_ANSWER + i]) & 0xffff0000u) != tag) __builtin_ia32_pause();
            const uint32_t e = list ? id[i] : i;
            if ((list || uses[i]) && (e + s) % 7 == 0) wrong += !holds(h, q.layer, e, at_slot(served, q.layer, v & 0xffffu));
        }
    }
    return unused;
}

static int post_test(struct nx_experts *x, uint32_t layers) {
    pthread_t gpu;
    served = x;
    struct nx_pager *p = nx_pager_start(x, mail, layers);
    CHECK(p && !pthread_create(&gpu, NULL, gpu_main, NULL));
    for (uint32_t s = 0, layer = 0, tokens = 1; s < STEPS; s++, layer = (layer + 1) % layers) {
        if (!layer) tokens = next() % 3 ? 1 : 1 + (uint32_t)(next() % 512);
        while (nx_pager_behind(p) > 100) usleep(50);
        step[s] = (struct step){.layer = layer, .tokens = tokens};
        CHECK(nx_pager_ask(p, layer, tokens, &step[s].at, &step[s].number));
        __atomic_store_n(&announced, s + 1, __ATOMIC_RELEASE);
        if (s % 400 == 399) usleep(20000); /* long enough for the pager to go to sleep */
    }
    pthread_join(gpu, NULL);
    CHECK(!wrong && nx_pager_ok(p));
    nx_pager_stop(p);
    return 0;
}

static int random_test(void) {
    enum { LAYERS = 5 };
    uint64_t most, budget = 0;
    if (make()) return 1;
    CHECK(!nx_experts_open(folder, 999)); /* of another model */
    struct nx_experts *x = nx_experts_open(folder, 12345);
    CHECK(x);
    for (uint32_t l = 0; l < LAYERS; l++) budget += 200ull * nx_experts_header(x)->layer[l].record;
    nx_experts_close(x);
    CHECK(x = start(LAYERS, 12345, budget, &most));
    const struct nx_expert_header *h = nx_experts_header(x);
    for (uint32_t l = 0; l < LAYERS; l++) {
        CHECK(nx_experts_slots(x, l) >= 128 && nx_experts_slots(x, l) <= NX_EXPERTS);
        CHECK((uint64_t)(NX_EXPERTS - nx_experts_slots(x, l)) * h->layer[l].record <= most);
        for (uint32_t i = 0; i < nx_experts_slots(x, l); i++) CHECK(holds(h, l, h->layer[l].order[i], at_slot(x, l, i)));
    }
    for (int round = 0; round < 400; round++) {
        const bool few = next() % 4 != 0;
        const uint32_t tokens = few ? 1 + (uint32_t)(next() % 15) : 16 + (uint32_t)(next() % 497);
        for (uint32_t l = 0; l < LAYERS; l++) {
            uint16_t ids[120], slots[NX_EXPERTS];
            uint32_t uses[NX_EXPERTS] = {0};
            for (uint32_t t = 0; t < tokens; t++)
                for (int k = 0; k < 8; k++) {
                    const uint32_t e = h->layer[l].order[next() % (next() % 256 + 1)];
                    uses[e]++;
                    if (few) ids[8 * t + k] = (uint16_t)e;
                }
            if (few) {
                CHECK(nx_experts_need(x, l, ids, 8 * tokens, slots));
                for (uint32_t i = 0; i < 8 * tokens; i++) {
                    CHECK(slots[i] < nx_experts_slots(x, l));
                    if (round % 8 == 0) CHECK(holds(h, l, ids[i], at_slot(x, l, slots[i])));
                }
                for (uint32_t i = 0; i < 8 * tokens; i++) for (uint32_t k = 0; k < i; k++) CHECK((ids[i] == ids[k]) == (slots[i] == slots[k]));
            } else {
                CHECK(nx_experts_batch(x, l, tokens, uses, slots));
                for (uint32_t e = 0; e < NX_EXPERTS; e++) if (uses[e] && (e + round) % 5 == 0) CHECK(holds(h, l, e, at_slot(x, l, slots[e])));
            }
            CHECK(nx_experts_after(x, l, LAYERS, tokens));
        }
    }
    uint8_t *rows = malloc(512 * 4096), row[4096];
    int tokens[512];
    CHECK(rows);
    for (int round = 0; round < 50; round++) {
        for (int i = 0; i < 512; i++) tokens[i] = (int)(next() % (round % 2 ? 300 : 20000));
        CHECK(nx_experts_embedding(x, tokens, 512, rows));
        for (int i = 0; i < 512; i += 7) CHECK(plain(h->embedding + (uint64_t)tokens[i] * 4096, row, 4096) && !memcmp(row, rows + i * 4096, 4096));
    }
    if (post_test(x, LAYERS)) return 1;
    tokens[0] = 20000;
    CHECK(!nx_experts_embedding(x, tokens, 1, rows)); /* past the end */
    const struct nx_expert_stats s = nx_experts_stats(x, true);
    printf("ok: %llu asked, %llu missed, %llu read ahead, %llu moved\n", (unsigned long long)s.asked, (unsigned long long)s.missed,
           (unsigned long long)s.ahead, (unsigned long long)s.moved);
    /* A model may close while a layer is read ahead (run this with -fsanitize=address). */
    CHECK(nx_experts_after(x, 0, LAYERS, 512));
    nx_experts_quiet(x);
    for (int i = 0; i < 2; i++) free(spare[i]);
    for (uint32_t l = 0; l < LAYERS; l++) free(memory[l]);
    usleep(50000);
    nx_experts_close(x);
    return 0;
}

static int replay(const char *trace, double gib) {
    enum { LAYERS = 40 };
    FILE *f = fopen(trace, "rb");
    struct stat st;
    CHECK(f && !fstat(fileno(f), &st) && st.st_size % 9 == 0);
    uint8_t (*row)[9] = malloc((size_t)st.st_size);
    const long rows = st.st_size / 9, generated = 512;
    CHECK(row && fread(row, 9, (size_t)rows, f) == (size_t)rows);
    fclose(f);
    uint64_t most;
    struct nx_experts *x = start(LAYERS, 0, (uint64_t)(gib * 1073741824.0), &most);
    CHECK(x);
    const struct nx_expert_header *h = nx_experts_header(x);
    long at = 0;
    const long prompt = rows - generated * LAYERS;
    while (at < prompt) { /* a row a token, layer by layer; the last layer has only the last token */
        const uint32_t l = row[at][0];
        uint32_t uses[NX_EXPERTS] = {0}, n = 0;
        uint16_t ids[8], slots[NX_EXPERTS];
        for (; at < prompt && row[at][0] == l; at++, n++) for (int k = 0; k < 8; k++) uses[ids[k] = row[at][1 + k]]++;
        CHECK(l < LAYERS && (n == 1 ? nx_experts_need(x, l, ids, 8, slots) : nx_experts_batch(x, l, n, uses, slots)));
        CHECK(nx_experts_after(x, l, LAYERS, n));
    }
    struct nx_expert_stats s = nx_experts_stats(x, true);
    printf("prompt: %llu asked, %llu missed (%.2f GiB, %.0f ms), %llu ahead, %llu moved\n", (unsigned long long)s.asked, (unsigned long long)s.missed,
           s.bytes / 1073741824.0, s.seconds * 1e3, (unsigned long long)s.ahead, (unsigned long long)s.moved);
    for (long t = 0; t < generated; t++)
        for (uint32_t l = 0; l < LAYERS; l++, at++) {
            uint16_t ids[8], slots[8];
            CHECK(row[at][0] == l);
            for (int k = 0; k < 8; k++) ids[k] = row[at][1 + k];
            CHECK(nx_experts_need(x, l, ids, 8, slots));
            if (t % 64 == 0) for (int k = 0; k < 8; k++) CHECK(holds(h, l, ids[k], at_slot(x, l, slots[k])));
            CHECK(nx_experts_after(x, l, LAYERS, 1));
        }
    s = nx_experts_stats(x, true);
    printf("generated: %.2f missed a token in %.2f stalls, %.2f ms a token, worst %.2f ms\n", (double)s.missed / generated, (double)s.stalls / generated,
           s.seconds * 1e3 / generated, s.worst * 1e3);
    nx_experts_close(x);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 4) { printf("usage: test_experts FOLDER [TRACE GIB]\n"); return 2; }
    folder = argv[1];
    return argc == 2 ? random_test() : replay(argv[2], atof(argv[3]));
}
