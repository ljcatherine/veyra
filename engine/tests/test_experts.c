/* Checks vy_experts.c: whatever is asked for, the slots hold those experts,
 * also while the GPU still runs the layer and the pager is ahead of it.
 *
 *   test_experts FOLDER                 makes a small pack there, and asks at random
 *   test_experts FOLDER TRACE GIB MIB   replays a routing trace on a real pack: rows
 *                                       of a layer and 8 experts, one byte each. MIB of
 *                                       rows are lent, and the spare buffers; -1: nothing is.
 *
 * Made with -DVY_EXPERTS_DRY, a replay needs no memory and only the first 128 KiB of a pack.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "vy_experts.h"

#define CHECK(ok) do { if (!(ok)) { printf("FAIL line %d: %s\n", __LINE__, #ok); return 1; } } while (0)

static uint64_t state = 88172645463325252ull;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }

static const char *folder;
static int piece[64];

/* The bytes of the pack at an offset, read the plain way. */
static bool plain(uint64_t at, void *to, uint32_t bytes) {
    for (uint32_t done = 0; done < bytes;) {
        const uint64_t in = (at + done) % VY_EXPERT_PIECE;
        const uint32_t n = VY_EXPERT_PIECE - in < bytes - done ? (uint32_t)(VY_EXPERT_PIECE - in) : bytes - done;
        const int i = (int)((at + done) / VY_EXPERT_PIECE);
        if (!piece[i]) {
            char name[1024];
            snprintf(name, sizeof name, "%s/part-%03d", folder, i);
            if ((piece[i] = open(name, O_RDONLY)) <= 0) return false;
        }
        const ssize_t got = pread(piece[i], (uint8_t *)to + done, n, (off_t)in);
        if (got <= 0) return false;
        done += (uint32_t)got;
    }
    return true;
}

static bool holds(const struct vy_expert_header *h, uint32_t layer, uint32_t expert, const uint8_t *memory) {
    static uint8_t want[4 << 20];
    const struct vy_expert_layer *l = &h->layer[layer];
    uint32_t place = 0;
    while (l->order[place] != expert) place++;
    const uint32_t bytes = l->bytes[0] + l->bytes[1] + l->bytes[2];
    if (!plain(l->offset + (uint64_t)place * l->record, want, bytes)) { printf("cannot read expert %u of layer %u\n", expert, layer); return false; }
    uint32_t from = 0, wrong = 0, last = 0;
    for (uint32_t i = 0; i < bytes; i++) if (want[i] != memory[i] && (last = i, !wrong++)) from = i;
    if (!wrong) return true;
    /* The first wrong byte, and then both read again: a single other bit that has gone or moved is the computer's memory. */
    const uint8_t file = want[from], slot = memory[from];
    const bool again = plain(l->offset + (uint64_t)place * l->record, want, bytes);
    printf("expert %u of layer %u, place %u at %llu: %u of %u bytes differ, from %u to %u; %02x in the file, %02x in the slot, then %02x and %02x\n",
           expert, layer, place, (unsigned long long)(l->offset + (uint64_t)place * l->record), wrong, bytes, from, last, file, slot,
           again ? want[from] : 0, memory[from]);
    return false;
}

/* Six layers with records of two sizes that cross the edge between two pieces.
 * The last is a draft layer. */
enum { LAYERS = 6, DRAFT = 5 };
static int make(void) {
    static struct vy_expert_header h;
    static uint32_t data[65536];
    static const uint32_t kind[LAYERS] = {0, 1, 0, 1, 0, 0};
    char name[1024];
    memcpy(h.magic, "NXEXPRT1", 8);
    h.header_bytes = sizeof h, h.layers = LAYERS, h.model_bytes = 12345;
    h.embedding = (sizeof h + 4095) / 4096 * 4096, h.embedding_row = 4096, h.embedding_rows = 20000;
    uint64_t at = h.embedding + (uint64_t)h.embedding_row * h.embedding_rows;
    for (uint32_t i = 0; i < h.layers; i++) {
        struct vy_expert_layer *l = &h.layer[i];
        l->bytes[0] = l->bytes[1] = 200000 + 60000 * kind[i], l->bytes[2] = 150000;
        l->record = (l->bytes[0] + l->bytes[1] + l->bytes[2] + 4095) / 4096 * 4096;
        l->offset = at, at += (uint64_t)VY_EXPERTS * l->record;
        double sum = 0;
        for (int e = 0; e < VY_EXPERTS; e++) l->order[e] = (uint16_t)((e * 37 + i) % VY_EXPERTS), sum += 1.0 / (e + 4);
        for (int e = 0; e < VY_EXPERTS; e++) l->use[l->order[e]] = (float)(8.0 / (e + 4) / sum);
    }
    CHECK(at > VY_EXPERT_PIECE);
    if (mkdir(folder, 0755)) { /* there already */ }
    int fd = -1;
    for (uint64_t done = 0; done < at; done += sizeof data) {
        if (done % VY_EXPERT_PIECE == 0) {
            if (fd >= 0) close(fd);
            snprintf(name, sizeof name, "%s/part-%03d", folder, (int)(done / VY_EXPERT_PIECE));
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

/* Memory as the engine lays it out: a group's slots, then what batches use. */
struct piece { uint64_t bytes, kept; uint32_t group; uint64_t at; };
static struct piece lent[16];
static int pieces;
static uint8_t *memory[VY_EXPERT_LAYERS], *spare[2];
static uint64_t groups, annex[VY_EXPERT_LAYERS];
static bool dry;

/* Every piece goes to the group that lacks most for what it gets. */
static struct vy_experts *start(uint32_t layers, uint64_t model_bytes, uint64_t budget, int64_t rows, uint64_t *most) {
    struct vy_experts *x = vy_experts_open(folder, model_bytes);
    if (!x) return NULL;
    const struct vy_expert_header *h = vy_experts_header(x);
    uint64_t used = 0, lack[VY_EXPERT_LAYERS] = {0};
    if (layers == LAYERS) vy_experts_alone(x, DRAFT, 40);
    *most = vy_experts_fit(x, layers, budget);
    for (groups = 0; vy_experts_bytes(x, (uint32_t)groups); groups++) used += vy_experts_bytes(x, (uint32_t)groups), annex[groups] = 0;
    if (!*most || used + 2 * *most > budget) { printf("FAIL %llu bytes of slots and 2 x %llu do not fit in %llu\n", (unsigned long long)used, (unsigned long long)*most, (unsigned long long)budget); return NULL; }
    printf("%.2f GiB of slots in %d groups, 2 x %.0f MiB on the way\n", used / 1073741824.0, (int)groups, *most / 1048576.0);
    for (uint32_t l = 0; l < layers; l++) lack[vy_experts_group(x, l)] += (uint64_t)VY_EXPERTS * h->layer[l].record;
    for (uint32_t g = 0; g < groups; g++) lack[g] -= vy_experts_bytes(x, g);
    pieces = 0;
    if (rows >= 0) for (int i = 0; i < 2; i++) lent[pieces++] = (struct piece){.bytes = *most};
    for (int i = 0; rows > 0 && i < 6; i++) { /* 7 times 64 KiB a row, twice that for one of them; 16 rows are always in use */
        const uint64_t bytes = (uint64_t)rows / 7 * (i ? 1 : 2);
        lent[pieces++] = (struct piece){.bytes = bytes / 4096 * 4096, .kept = bytes / 32};
    }
    for (int i = 0; i < pieces; i++) {
        uint32_t to = 0;
        for (uint32_t g = 1; g < groups; g++)
            if ((double)lack[g] / (annex[g] + lent[i].bytes) > (double)lack[to] / (annex[to] + lent[i].bytes)) to = g;
        lent[i].group = to, lent[i].at = vy_experts_bytes(x, to) + annex[to];
        annex[to] += lent[i].bytes;
    }
    for (uint32_t g = 0; g < groups; g++) {
        const uint64_t bytes = vy_experts_bytes(x, g) + annex[g];
        if (!dry && posix_memalign((void **)&memory[g], 4096, bytes)) return NULL;
        if (!vy_experts_place(x, g, memory[g], bytes)) return NULL;
    }
    for (int i = 0; i < pieces; i++) vy_experts_keep(x, lent[i].group, lent[i].at, lent[i].kept);
    for (int i = 0; i < 2 && !dry; i++) {
        if (rows >= 0) spare[i] = memory[lent[i].group] + lent[i].at;
        else if (posix_memalign((void **)&spare[i], 4096, *most)) return NULL;
    }
    vy_experts_spare(x, spare[0], spare[1], *most);
    return vy_experts_load(x) ? x : NULL;
}

/* What a batch does with its memory, and a step with the first rows. */
static void scribble(bool batch) {
    for (int i = 0; i < pieces; i++) {
        memset(memory[lent[i].group] + lent[i].at, 0x5a, lent[i].kept);
        if (batch) memset(memory[lent[i].group] + lent[i].at + lent[i].kept, (int)next(), lent[i].bytes - lent[i].kept);
    }
}
static bool kept(void) {
    for (int i = 0; i < pieces; i++) for (uint64_t k = 0; k < lent[i].kept; k++) if (memory[lent[i].group][lent[i].at + k] != 0x5a) return false;
    return true;
}

static uint8_t *at_slot(struct vy_experts *x, uint32_t layer, uint32_t slot, bool batch) {
    const uint32_t n = vy_experts_slots(x, layer), record = vy_experts_header(x)->layer[layer].record;
    return !batch || slot < n ? memory[vy_experts_group(x, layer)] + (size_t)slot * record : spare[layer % 2] + (size_t)(slot - n) * record;
}

/* What the GPU does: asks, waits, and only then uses the slots. It runs
 * behind the thread that announces its questions. */
struct step { uint32_t layer, tokens, at, number; };
enum { STEPS = 3600 };
static struct step step[STEPS];
static volatile uint32_t mail[VY_MAIL_WORDS], announced, passed;
static struct vy_experts *served;
static struct vy_pager *asked;
static int wrong;

/* It reads some 40 GB, so the drive decides how long it takes: 40 to 160 s here. After 14 minutes: who waits for what? */
static void *watch(void *unused) {
    for (int s = 0; s < 840; s++) usleep(999999);
    printf("FAIL still running: %u steps announced, %u passed\n", announced, passed);
    if (asked) vy_pager_report(asked, stdout);
    fflush(stdout);
    _exit(1);
    return unused;
}

static void *gpu_main(void *unused) {
    const struct vy_expert_header *h = vy_experts_header(served);
    uint64_t seed = 12345;
    for (uint32_t s = 0; s < STEPS; s++) {
        while (s >= __atomic_load_n(&announced, __ATOMIC_ACQUIRE)) __builtin_ia32_pause();
        const struct step q = step[s];
        const uint32_t tag = q.number << 16;
        const bool list = q.tokens <= VY_LIST_TOKENS;
        uint32_t id[8 * VY_LIST_TOKENS], uses[VY_EXPERTS] = {0};
        for (uint32_t i = 0; i < 8 * q.tokens; i++) {
            seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
            const uint32_t e = h->layer[q.layer].order[seed % (seed / 256 % 256 + 1)];
            uses[e]++;
            if (list) id[i] = e;
        }
        const uint32_t n = list ? 8 * q.tokens : VY_EXPERTS;
        for (uint32_t i = 0; i < n; i++) mail[q.at + i] = tag | (list ? id[i] : uses[i]);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t v;
            while (((v = mail[q.at + VY_LETTER_ANSWER + i]) & 0xffff0000u) != tag) __builtin_ia32_pause();
            const uint32_t e = list ? id[i] : i;
            if ((list || uses[i]) && (e + s) % 7 == 0) wrong += !holds(h, q.layer, e, at_slot(served, q.layer, v & 0xffffu, !list));
        }
        __atomic_store_n(&passed, s + 1, __ATOMIC_RELEASE);
    }
    return unused;
}

static int post_test(struct vy_experts *x) {
    pthread_t gpu;
    bool on = false;
    served = x;
    struct vy_pager *p = vy_pager_start(x, mail, LAYERS);
    CHECK(p && !pthread_create(&gpu, NULL, gpu_main, NULL));
    asked = p;
    for (uint32_t s = 0, layer = 0, tokens = 1; s < STEPS; s++) {
        if (!layer) {
            tokens = next() % 3 ? 1 + (uint32_t)(next() % 3) : 1 + (uint32_t)(next() % 512);
            if (on != (tokens <= VY_LIST_TOKENS)) { /* what the engine does between two steps */
                while (__atomic_load_n(&passed, __ATOMIC_ACQUIRE) < s) usleep(20);
                while (vy_pager_behind(p)) usleep(20);
                CHECK(kept() && vy_experts_lend(x, on = !on));
                scribble(!on);
            }
        }
        while (vy_pager_behind(p) > 100) usleep(50);
        /* A prompt's last layer, and a draft layer, run for one token. */
        step[s] = (struct step){.layer = layer, .tokens = layer == DRAFT || (layer == DRAFT - 1 && tokens > VY_LIST_TOKENS) ? 1 : tokens};
        CHECK(vy_pager_ask(p, layer, step[s].tokens, &step[s].at, &step[s].number));
        __atomic_store_n(&announced, s + 1, __ATOMIC_RELEASE);
        if (s % 400 == 399) usleep(20000); /* long enough for the pager to go to sleep */
        layer = (layer + 1) % (tokens <= VY_LIST_TOKENS ? LAYERS : DRAFT);
    }
    pthread_join(gpu, NULL);
    CHECK(!wrong && vy_pager_ok(p) && kept());
    asked = NULL;
    vy_pager_stop(p);
    return 0;
}

static double seconds(void);
static int random_test(void) {
    uint64_t most, budget = 0;
    const double begin = seconds();
    pthread_t watcher;
    CHECK(!pthread_create(&watcher, NULL, watch, NULL) && !pthread_detach(watcher));
    if (make()) return 1;
    printf("made after %.0f s\n", seconds() - begin);
    CHECK(!vy_experts_open(folder, 999)); /* of another model */
    struct vy_experts *x = vy_experts_open(folder, 12345);
    CHECK(x);
    for (uint32_t l = 0; l < LAYERS; l++) budget += (l == DRAFT ? 40ull : 200ull) * vy_experts_header(x)->layer[l].record;
    vy_experts_close(x);
    CHECK(x = start(LAYERS, 12345, budget, 21 << 20, &most));
    const struct vy_expert_header *h = vy_experts_header(x);
    CHECK(groups == 2 && vy_experts_group(x, 0) == vy_experts_group(x, DRAFT) && vy_experts_group(x, 0) != vy_experts_group(x, 1));
    scribble(true);
    bool on = false;
    for (int round = 0; round < 300; round++) {
        const bool few = next() % 4 != 0, even = next() % 5 == 0;
        const uint32_t all = few ? 1 + (uint32_t)(next() % 15) : 16 + (uint32_t)(next() % 497);
        CHECK(kept());
        if (on != few && (!few || next() % 4)) { CHECK(vy_experts_lend(x, on = few)); scribble(!on); }
        for (uint32_t l = 0; l < (few ? LAYERS : DRAFT); l++) {
            const uint32_t tokens = l == DRAFT || (l == DRAFT - 1 && !few) ? 1 : all;
            const bool list = tokens <= VY_LIST_TOKENS;
            uint16_t ids[120], slots[VY_EXPERTS];
            uint32_t uses[VY_EXPERTS] = {0};
            for (uint32_t t = 0; t < tokens; t++)
                for (int k = 0; k < 8; k++) {
                    const uint32_t e = h->layer[l].order[next() % (even ? 256 : next() % 256 + 1)];
                    uses[e]++;
                    if (list) ids[8 * t + k] = (uint16_t)e;
                }
            if (list) {
                CHECK(vy_experts_need(x, l, ids, 8 * tokens, slots));
                for (uint32_t i = 0; i < 8 * tokens; i++) CHECK(on || slots[i] < vy_experts_slots(x, l));
                for (uint32_t i = 0; i < 8 * tokens; i++) for (uint32_t k = 0; k < i; k++) CHECK((ids[i] == ids[k]) == (slots[i] == slots[k]));
            } else CHECK(vy_experts_batch(x, l, tokens, uses, slots));
            /* The GPU runs the layer before and after the pager has read ahead. */
            for (int later = 0; later < 2; later++) {
                if (later) CHECK(vy_experts_after(x, l, LAYERS, tokens));
                if (list) {
                    if (round % 8 == 0) for (uint32_t i = 0; i < 8 * tokens; i++) CHECK(holds(h, l, ids[i], at_slot(x, l, slots[i], false)));
                } else for (uint32_t e = 0; e < VY_EXPERTS; e++) if (uses[e] && (e + round) % 5 == 0) CHECK(holds(h, l, e, at_slot(x, l, slots[e], true)));
            }
        }
    }
    uint8_t *rows = malloc(512 * 4096), row[4096];
    int tokens[512];
    CHECK(rows);
    for (int round = 0; round < 50; round++) {
        for (int i = 0; i < 512; i++) tokens[i] = (int)(next() % (round % 2 ? 300 : 20000));
        CHECK(vy_experts_embedding(x, tokens, 512, rows));
        for (int i = 0; i < 512; i += 7) CHECK(plain(h->embedding + (uint64_t)tokens[i] * 4096, row, 4096) && !memcmp(row, rows + i * 4096, 4096));
    }
    CHECK(vy_experts_lend(x, false));
    scribble(true);
    printf("asked at random until %.0f s\n", seconds() - begin);
#ifndef __SANITIZE_THREAD__ /* it does not know the order that the mail gives */
    if (post_test(x)) return 1;
#endif
    tokens[0] = 20000;
    CHECK(!vy_experts_embedding(x, tokens, 1, rows)); /* past the end */
    const struct vy_expert_stats s = vy_experts_stats(x, true);
    printf("ok after %.0f s: %llu asked, %llu missed, %llu read ahead, %llu moved\n", seconds() - begin, (unsigned long long)s.asked,
           (unsigned long long)s.missed, (unsigned long long)s.ahead, (unsigned long long)s.moved);
    /* A model may close while a layer is read ahead (run this with -fsanitize=address). */
    CHECK(vy_experts_lend(x, false) && vy_experts_after(x, 0, LAYERS, 512));
    vy_experts_quiet(x);
    for (uint32_t g = 0; g < groups; g++) vy_free_aligned(memory[g]);
    usleep(50000);
    vy_experts_close(x);
    free(rows);
    return 0;
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int replay(const char *trace, double gib, int mib) {
    enum { TRACED = 40, GENERATED = 512 };
    FILE *f = fopen(trace, "rb");
    struct stat st;
    CHECK(f && !fstat(fileno(f), &st) && st.st_size % 9 == 0);
    uint8_t (*row)[9] = malloc((size_t)st.st_size);
    const long rows = st.st_size / 9, prompt = rows - GENERATED * TRACED;
    CHECK(row && fread(row, 9, (size_t)rows, f) == (size_t)rows);
    fclose(f);
#ifdef VY_EXPERTS_DRY
    dry = true;
#endif
    uint64_t most;
    struct vy_experts *x = start(TRACED, 0, (uint64_t)(gib * 1073741824.0), mib < 0 ? -1 : (int64_t)mib << 20, &most);
    CHECK(x);
    const struct vy_expert_header *h = vy_experts_header(x);
    long at = 0;
    while (at < prompt) { /* a row a token, layer by layer; the last layer has only the last token */
        const uint32_t l = row[at][0];
        uint32_t uses[VY_EXPERTS] = {0}, n = 0;
        uint16_t ids[8], slots[VY_EXPERTS];
        for (; at < prompt && row[at][0] == l; at++, n++) for (int k = 0; k < 8; k++) uses[ids[k] = row[at][1 + k]]++;
        CHECK(l < TRACED && (n == 1 ? vy_experts_need(x, l, ids, 8, slots) : vy_experts_batch(x, l, n, uses, slots)));
        CHECK(vy_experts_after(x, l, TRACED - 1, n));
    }
    struct vy_expert_stats s = vy_experts_stats(x, true);
    printf("prompt: %llu asked, %llu missed (%.2f GiB, %.0f ms), %llu ahead, %llu moved\n", (unsigned long long)s.asked, (unsigned long long)s.missed,
           s.bytes / 1073741824.0, s.seconds * 1e3, (unsigned long long)s.ahead, (unsigned long long)s.moved);
    if (mib >= 0) CHECK(vy_experts_lend(x, true));
    const double begin = seconds();
    long missed = 0, stalls = 0;
    static long stall[TRACED][9];
    for (long t = 0; t < GENERATED; t++)
        for (uint32_t l = 0; l < TRACED; l++, at++) {
            uint16_t ids[8], slots[8];
            CHECK(row[at][0] == l);
            for (int k = 0; k < 8; k++) ids[k] = row[at][1 + k];
            const uint64_t before = vy_experts_stats(x, false).missed;
            CHECK(vy_experts_need(x, l, ids, 8, slots));
            const long m = (long)(vy_experts_stats(x, false).missed - before);
            missed += m, stalls += m > 0, stall[l][m]++;
            if (!dry && t % 64 == 0) for (int k = 0; k < 8; k++) CHECK(holds(h, l, ids[k], at_slot(x, l, slots[k], false)));
            CHECK(vy_experts_after(x, l, TRACED, 1));
        }
    const double took = seconds() - begin;
    s = vy_experts_stats(x, true);
    printf("generated: %.2f missed a token in %.2f stalls, %.2f ms a token, worst %.2f ms\n", (double)missed / GENERATED, (double)stalls / GENERATED,
           s.seconds * 1e3 / GENERATED, s.worst * 1e3);
    if (dry) printf("the policy itself takes %.1f us a token\n", took * 1e6 / GENERATED);
    if (dry) for (uint32_t l = 0; l < TRACED; l++) for (int m = 1; m < 9; m++) if (stall[l][m]) printf("stall %u %d %ld\n", h->layer[l].record / 1024, m, stall[l][m]);
    /* Another turn: 64 of those tokens as a prompt, then the answer once more. */
    if (mib >= 0) CHECK(vy_experts_lend(x, false));
    const uint64_t kept_back = vy_experts_stats(x, true).moved;
    for (uint32_t l = 0; l < TRACED; l++) {
        uint32_t uses[VY_EXPERTS] = {0};
        uint16_t ids[8], slots[VY_EXPERTS];
        for (long t = 0; t < 64; t++) for (int k = 0; k < 8; k++) uses[ids[k] = row[prompt + (256 + t) * TRACED + l][1 + k]]++;
        CHECK(l == TRACED - 1 ? vy_experts_need(x, l, ids, 8, slots) : vy_experts_batch(x, l, 64, uses, slots));
        CHECK(vy_experts_after(x, l, TRACED - 1, l == TRACED - 1 ? 1 : 64));
    }
    s = vy_experts_stats(x, true);
    if (mib >= 0) CHECK(vy_experts_lend(x, true));
    for (long t = 320; t < GENERATED; t++)
        for (uint32_t l = 0; l < TRACED; l++) {
            uint16_t ids[8], slots[8];
            for (int k = 0; k < 8; k++) ids[k] = row[prompt + t * TRACED + l][1 + k];
            CHECK(vy_experts_need(x, l, ids, 8, slots) && vy_experts_after(x, l, TRACED, 1));
        }
    printf("another turn: %llu experts kept back, %llu missed or read ahead by its prompt of 64, then %.2f missed a token\n", (unsigned long long)kept_back,
           (unsigned long long)(s.missed + s.ahead), (double)vy_experts_stats(x, true).missed / (GENERATED - 320));
    vy_experts_close(x);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 5) { printf("usage: test_experts FOLDER [TRACE GIB MIB]\n"); return 2; }
    folder = argv[1];
    return argc == 2 ? random_test() : replay(argv[2], atof(argv[3]), atoi(argv[4]));
}
