/* See vy_experts.h. SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vy_experts.h"
#include "vy_port.h"
#include "vy_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

/* With too much on its way at once, the console lets some reads sleep for half
 * a second: 8 MiB alone, but 6 MiB while the n-gram table is read as well. */
enum { FLYING = 5 << 20 };
enum { SHARE = 64 << 10 }; /* reads that meet within such a piece of a file both fetch it */
enum { STACK = 128 << 10 }; /* of a reader */
enum { BLOCK = 4096, PIECES = 128, THREADS_MAX = 96, QUEUE = 1 << 15, PART = 512 << 10, ROWS = 8192, ROWS_BYTES = 16 << 20, NONE = 0xffff };

/* A use counts for this much less with every token after it. */
static const double DECAY = 0.995;

struct ticket { atomic_int left; atomic_bool failed; };
struct part { uint64_t at; const uint8_t *from; uint8_t *to; uint32_t bytes; struct ticket *ticket; }; /* from a file, or from memory */

struct pool { /* the experts of a layer */
    uint32_t group, slots;          /* where they live, and how many slots the layer brought there */
    uint32_t here, least;           /* of them in slots that stay, and how many a batch needs there */
    uint16_t slot[VY_EXPERTS];      /* where an expert is */
    double score[VY_EXPERTS], gain; /* recent uses a token, in units that grow */
    uint32_t mark[VY_EXPERTS], step;
};

/* Layers with records of one size share their slots. Behind those that stay
 * are slots that experts only have while tokens are generated. */
enum { EMPTY = 0xffff, CLOSED = 0xfffe, KEPT = 0xfffd }; /* no expert, and may there be one? KEPT: never */
struct group {
    uint8_t *memory;
    uint32_t record, slots, all;
    uint16_t *holds; /* layer * 256 + expert */
};

struct spare { /* experts of one layer on their way through a batch */
    uint8_t *memory;
    int layer;
    uint32_t count, room;
    uint16_t expert[VY_EXPERTS]; /* NONE where a read was called off */
    struct ticket ticket[VY_EXPERTS];
};

/* What a reader is doing, for the report: since when, 0 if nothing, and where. */
struct reader { _Atomic uint64_t since, at; };

struct vy_experts {
    struct vy_expert_header *head;
    int fd[PIECES], pieces, threads;
    uint64_t size, spare_bytes;
    struct pool pool[VY_EXPERT_LAYERS];
    struct group group[VY_EXPERT_LAYERS];
    uint32_t layers, groups;
    bool lent;
    struct spare spare[2];
    uint32_t alone, alone_slots; /* vy_experts_alone(), or VY_EXPERT_LAYERS */
    uint32_t list_tokens; /* vy_experts_list_tokens() */
    int settle; /* a layer whose spare experts may take slots once the GPU is done with it */
    pthread_t thread[THREADS_MAX];
    void *stacks;
    struct reader reader[THREADS_MAX];
    atomic_int readers;
    pthread_mutex_t mu;
    pthread_cond_t wake;
    bool stop;
    uint32_t head_at, tail, flying; /* bytes being read */
    struct part queue[QUEUE];
    uint8_t *row;
    int row_token[ROWS];
    uint32_t rows;
    struct vy_expert_stats stats;
    struct vy_need *_Atomic need; /* vy_experts_watch() */
};

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Reading. */

static bool trouble(uint64_t at, uint64_t bytes, long got, int error) {
    static atomic_flag said = ATOMIC_FLAG_INIT;
    if (!atomic_flag_test_and_set(&said))
        fprintf(stderr, "veyra: reading %llu bytes of the experts at %llu gave %ld: %s\n", (unsigned long long)bytes,
                (unsigned long long)at, got, got < 0 ? strerror(error) : "too little");
    return false;
}

static bool read_file(const struct vy_experts *x, uint8_t *buffer, const struct part *p) {
    const uint64_t first = p->at / BLOCK * BLOCK, need = p->at + p->bytes, end = (need + BLOCK - 1) / BLOCK * BLOCK;
    for (uint64_t at = first; at < need;) {
        const int i = (int)(at / VY_EXPERT_PIECE);
        const uint64_t in = at % VY_EXPERT_PIECE, n = VY_EXPERT_PIECE - in < end - at ? VY_EXPERT_PIECE - in : end - at;
        if (i >= x->pieces) return trouble(at, n, 0, 0);
        const ssize_t got = pread(x->fd[i], buffer + (at - first), (size_t)n, (off_t)in);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return trouble(at, n, (long)got, errno);
        at += (uint64_t)got;
        if (at < need && at % BLOCK) return trouble(at, n, (long)got, 0); /* the file ends too early */
    }
    memcpy(p->to, buffer + (p->at - first), p->bytes);
    return true;
}

static bool may_start(const struct vy_experts *x) {
    if (x->head_at == x->tail) return false;
    const struct part *p = &x->queue[x->head_at % QUEUE];
    return p->from || !x->flying || x->flying + p->bytes <= FLYING;
}

static void *thread_main(void *arg) {
    struct vy_experts *x = arg;
    struct reader *me = &x->reader[atomic_fetch_add(&x->readers, 1)];
    void *buffer = NULL;
    if (posix_memalign(&buffer, 1 << 14, PART + SHARE + 2 * BLOCK)) {
        fprintf(stderr, "veyra: no memory to read experts through\n");
        buffer = NULL;
    }
    pthread_mutex_lock(&x->mu);
    for (;;) {
        while (!x->stop && !may_start(x)) pthread_cond_wait(&x->wake, &x->mu);
        if (x->stop) break;
        const struct part p = x->queue[x->head_at++ % QUEUE];
        const uint32_t flies = p.from ? 0 : p.bytes;
        x->flying += flies;
        if (may_start(x)) pthread_cond_signal(&x->wake); /* whoever it was meant for may have found no room */
        pthread_mutex_unlock(&x->mu);
        bool ok = true;
        atomic_store_explicit(&me->at, p.at, memory_order_relaxed);
        atomic_store_explicit(&me->since, (uint64_t)(now() * 1e6), memory_order_relaxed);
        if (p.from) memcpy(p.to, p.from, p.bytes);
        else ok = buffer && read_file(x, buffer, &p);
        atomic_store_explicit(&me->since, 0, memory_order_relaxed);
        if (!ok) atomic_store(&p.ticket->failed, true);
        atomic_fetch_sub_explicit(&p.ticket->left, 1, memory_order_release);
        pthread_mutex_lock(&x->mu);
        x->flying -= flies;
    }
    pthread_mutex_unlock(&x->mu);
    vy_free_aligned(buffer);
    return NULL;
}

/* Splits a copy into parts, which the console reads side by side. */
static void submit(struct vy_experts *x, struct ticket *t, uint64_t at, const uint8_t *from, uint8_t *to, uint64_t bytes) {
    const uint64_t parts = (bytes + PART - 1) / PART, each = (bytes + parts * BLOCK - 1) / (parts * BLOCK) * BLOCK;
#ifdef VY_EXPERTS_DRY
    return; /* a trace is replayed for its misses alone */
#endif
    pthread_mutex_lock(&x->mu);
    for (uint64_t done = 0, end, k = 1; done < bytes; done = end, k++) {
        end = k * each;
        if (!from && end < bytes) end = (at + end + SHARE / 2) / SHARE * SHARE - at;
        if (end > bytes) end = bytes;
        const uint32_t n = (uint32_t)(end - done);
        while (x->tail - x->head_at == QUEUE) {
            pthread_mutex_unlock(&x->mu);
            usleep(200);
            pthread_mutex_lock(&x->mu);
        }
        atomic_fetch_add_explicit(&t->left, 1, memory_order_relaxed);
        x->queue[x->tail++ % QUEUE] = (struct part){at + done, from ? from + done : NULL, to + done, n, t};
        pthread_cond_signal(&x->wake);
    }
    pthread_mutex_unlock(&x->mu);
}

static bool finish(struct ticket *t) {
    while (atomic_load_explicit(&t->left, memory_order_acquire) > 0) __builtin_ia32_pause();
    return !atomic_exchange(&t->failed, false);
}

/* All reads into a spare buffer, needed or not: before its memory is used again. */
static bool finish_spare(struct spare *s) {
    bool ok = true;
    for (uint32_t i = 0; i < VY_EXPERTS; i++) ok = finish(&s->ticket[i]) && ok;
    return ok;
}

static void start_threads(struct vy_experts *x, int threads) {
    int error = 0;
    /* Stacks of their own, or the console gives every thread 2 MiB. */
    if (posix_memalign(&x->stacks, 1 << 14, (size_t)threads * STACK)) { x->stacks = NULL; return; }
    for (; x->threads < threads && !error; x->threads += !error) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        error = pthread_attr_setstack(&attr, (uint8_t *)x->stacks + (size_t)x->threads * STACK, STACK);
        if (!error) error = pthread_create(&x->thread[x->threads], &attr, thread_main, x);
        pthread_attr_destroy(&attr);
    }
    if (error) fprintf(stderr, "veyra: %d of %d threads for experts: %s\n", x->threads, threads, strerror(error));
}

struct vy_experts *vy_experts_open(const char *folder, uint64_t model_bytes) {
    struct vy_experts *x = calloc(1, sizeof *x);
    struct stat st;
    char name[1024];
    if (!x) return NULL;
    x->settle = -1;
    x->alone = VY_EXPERT_LAYERS, x->list_tokens = VY_LIST_TOKENS;
    x->spare[0].layer = x->spare[1].layer = -1;
    for (int i = 0; i < ROWS; i++) x->row_token[i] = -1;
    pthread_mutex_init(&x->mu, NULL);
    pthread_cond_init(&x->wake, NULL);
    for (; x->pieces < PIECES; x->pieces++) {
        snprintf(name, sizeof name, "%s/part-%03d", folder, x->pieces);
        int fd = open(name, O_RDONLY | O_DIRECT);
        if (fd < 0 && errno != ENOENT) fd = open(name, O_RDONLY);
        if (fd < 0) break;
        x->fd[x->pieces] = fd;
        if (fstat(fd, &st) || x->size != (uint64_t)x->pieces * VY_EXPERT_PIECE) {
            fprintf(stderr, "veyra: %s does not follow the piece before it\n", name);
            x->pieces++;
            vy_experts_close(x);
            return NULL;
        }
        x->size += (uint64_t)st.st_size;
    }
    const uint64_t room = (sizeof *x->head + BLOCK - 1) / BLOCK * BLOCK;
    void *head = NULL;
    if (!x->pieces || x->size < room || posix_memalign(&head, 1 << 14, room)) {
        fprintf(stderr, "veyra: no experts in %s\n", folder);
        vy_experts_close(x);
        return NULL;
    }
    x->head = head;
    bool good = pread(x->fd[0], head, room, 0) == (ssize_t)room && !memcmp(x->head->magic, "NXEXPRT1", 8) &&
                x->head->header_bytes == sizeof *x->head && x->head->layers && x->head->layers <= VY_EXPERT_LAYERS &&
                x->head->embedding_row <= PART;
    for (uint32_t l = 0; good && l < x->head->layers; l++) {
        const struct vy_expert_layer *e = &x->head->layer[l];
        good = e->record && e->record % VY_EXPERT_ALIGN == 0 && e->offset % VY_EXPERT_ALIGN == 0 &&
               (uint64_t)e->bytes[0] + e->bytes[1] + e->bytes[2] <= e->record &&
               e->offset + (uint64_t)VY_EXPERTS * e->record <= x->size;
        for (uint32_t i = 0; good && i < VY_EXPERTS; i++) good = e->order[i] < VY_EXPERTS;
    }
    if (!good || (model_bytes && x->head->model_bytes != model_bytes && (uint64_t)x->head->rest * VY_EXPERT_ALIGN != model_bytes)) {
        fprintf(stderr, "veyra: the experts in %s are %s\n", folder, good ? "of another model" : "damaged");
        vy_experts_close(x);
        return NULL;
    }
    const char *want = getenv("VEYRA_EXPERT_THREADS");
    int threads = want ? atoi(want) : 32;
    if (threads < 1) threads = 1;
    if (threads > THREADS_MAX) threads = THREADS_MAX;
    start_threads(x, threads);
    /* Rows of the embeddings that were used last. Here, so that what the experts may take later is right for all types. */
    const uint32_t row = x->head->embedding_row;
    x->rows = !row ? 0 : row > ROWS_BYTES / ROWS ? ROWS_BYTES / row : ROWS;
    x->row = malloc((size_t)x->rows * row + 1);
    if (!x->threads || !x->row) { vy_experts_close(x); return NULL; }
    return x;
}

void vy_experts_close(struct vy_experts *x) {
    if (!x) return;
    pthread_mutex_lock(&x->mu);
    x->stop = true;
    pthread_cond_broadcast(&x->wake);
    pthread_mutex_unlock(&x->mu);
    for (int i = 0; i < x->threads; i++) pthread_join(x->thread[i], NULL);
    for (uint32_t i = 0; i < VY_EXPERT_LAYERS; i++) free(x->group[i].holds);
    vy_free_aligned(x->stacks);
    for (int i = 0; i < x->pieces; i++) close(x->fd[i]);
    vy_free_aligned(x->head);
    free(x->row);
    free(x);
}

const struct vy_expert_header *vy_experts_header(const struct vy_experts *x) { return x->head; }

uint64_t vy_experts_mark(const struct vy_experts *x) {
    enum { SAMPLE = 1024 };
    uint8_t sample[SAMPLE] = {0}, all[32];
    uint64_t mark;
    void *buffer = NULL;
    struct vy_sha256 s;
    vy_sha256_init(&s);
    vy_sha256_add(&s, x->head, sizeof *x->head);
    if (posix_memalign(&buffer, 1 << 14, SAMPLE + 2 * BLOCK)) return 0;
    for (uint32_t l = 0; l < x->head->layers; l++) {
        const struct vy_expert_layer *e = &x->head->layer[l];
        const struct part p = {.at = e->offset + (uint64_t)VY_EXPERTS / 2 * e->record, .to = sample, .bytes = SAMPLE};
        if (read_file(x, buffer, &p)) vy_sha256_add(&s, sample, SAMPLE);
    }
    vy_free_aligned(buffer);
    vy_sha256_end(s, all);
    memcpy(&mark, all, sizeof mark);
    return mark;
}

/* Where experts are. */

struct offer { double worth; uint16_t layer; };
static int by_worth(const void *a, const void *b) {
    const struct offer *x = a, *y = b;
    return x->worth != y->worth ? (x->worth < y->worth) - (x->worth > y->worth) : (x->layer > y->layer) - (x->layer < y->layer);
}

void vy_experts_alone(struct vy_experts *x, uint32_t layer, uint32_t slots) {
    x->alone = layer;
    x->alone_slots = slots < 8 ? 8 : slots < VY_EXPERTS ? slots : VY_EXPERTS;
}

/* One buffer for all slots of a record size, or several if it got too large
 * for one binding, lent memory included. */
static void share(struct vy_experts *x, uint32_t layers) {
    for (uint32_t i = 0; i < VY_EXPERT_LAYERS; i++) free(x->group[i].holds);
    memset(x->group, 0, sizeof x->group);
    x->groups = 0, x->layers = layers;
    for (uint32_t l = 0; l < layers; l++) x->pool[l].group = NONE;
    for (uint32_t l = 0; l < layers; l++) {
        const uint32_t record = x->head->layer[l].record;
        uint64_t bytes = 0;
        uint32_t n = 0, i = 0;
        if (x->pool[l].group != NONE) continue;
        for (uint32_t k = l; k < layers; k++) if (x->head->layer[k].record == record) bytes += (uint64_t)x->pool[k].slots * record, n++;
        const uint32_t parts = (uint32_t)(bytes / VY_EXPERT_GROUP) + 1;
        for (uint32_t k = l; k < layers; k++) {
            if (x->head->layer[k].record != record) continue;
            struct group *g = &x->group[x->pool[k].group = x->groups + i++ * parts / n];
            g->record = record, g->slots += x->pool[k].slots;
        }
        x->groups += parts;
    }
}

uint32_t vy_experts_list_tokens(const struct vy_experts *x) { return x->list_tokens; }

uint64_t vy_experts_plan(struct vy_experts *x, uint32_t layers, uint64_t budget, uint64_t spare) {
    static struct offer offers[VY_EXPERT_LAYERS * VY_EXPERTS];
    const uint32_t few = 8 * (x->list_tokens + 1); /* what a few tokens choose at most, and a little more */
    uint32_t n = 0;
    uint64_t used = 0;
    if (layers > x->head->layers) layers = x->head->layers;
    memset(x->pool, 0, sizeof x->pool);
    for (uint32_t l = 0; l < layers; l++) {
        const struct vy_expert_layer *e = &x->head->layer[l];
        if (l == x->alone) {
            x->pool[l].slots = x->alone_slots;
            used += (uint64_t)x->alone_slots * e->record;
            continue;
        }
        const uint64_t through = spare / e->record;
        uint32_t least = through >= VY_EXPERTS ? 0 : VY_EXPERTS - (uint32_t)through;
        if (least < few) least = few;
        x->pool[l].slots = x->pool[l].least = least;
        used += (uint64_t)least * e->record;
        for (uint32_t i = least; i < VY_EXPERTS; i++) offers[n++] = (struct offer){(double)e->use[e->order[i]] / e->record, (uint16_t)l};
    }
    qsort(offers, n, sizeof *offers, by_worth);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t record = x->head->layer[offers[i].layer].record;
        if (used + record > budget) continue;
        used += record;
        x->pool[offers[i].layer].slots++;
    }
    for (uint32_t l = 0; l < layers; l++) {
        struct pool *p = &x->pool[l];
        p->gain = 1;
        for (uint32_t e = 0; e < VY_EXPERTS; e++) p->score[e] = x->head->layer[l].use[e], p->slot[e] = NONE;
    }
    share(x, layers);
    return used;
}

uint64_t vy_experts_fit(struct vy_experts *x, uint32_t layers, uint64_t budget) {
    uint64_t best = 0, most = 0;
    double fewest = 0;
    if (layers > x->head->layers) layers = x->head->layers;
    for (uint32_t l = 0; l < layers; l++) if (l != x->alone && x->head->layer[l].record > most) most = x->head->layer[l].record;
    for (int small = 0; small < 2 && !best; small++) {
        x->list_tokens = small ? VY_LIST_TOKENS_SMALL : VY_LIST_TOKENS;
        for (uint64_t spare = 8 * most; spare <= (VY_EXPERTS - 8 * (x->list_tokens + 1)) * most && 2 * spare < budget; spare += 4 * most) {
            double missing = 0;
            if (vy_experts_plan(x, layers, budget - 2 * spare, spare) > budget - 2 * spare) continue;
            for (uint32_t l = 0; l < layers; l++)
                for (uint32_t i = l == x->alone ? VY_EXPERTS : x->pool[l].slots; i < VY_EXPERTS; i++) missing += x->head->layer[l].use[x->head->layer[l].order[i]];
            if (!best || missing < fewest) best = spare, fewest = missing;
        }
    }
    if (best) vy_experts_plan(x, layers, budget - 2 * best, best);
    return best;
}

void vy_experts_quiet(struct vy_experts *x) {
    pthread_mutex_lock(&x->mu);
    /* What nobody has started on need not be read any more. */
    for (; x->head_at != x->tail; x->head_at++) atomic_fetch_sub(&x->queue[x->head_at % QUEUE].ticket->left, 1);
    pthread_mutex_unlock(&x->mu);
    for (int i = 0; i < 2; i++) finish_spare(&x->spare[i]), x->spare[i].layer = -1;
}

uint32_t vy_experts_group(const struct vy_experts *x, uint32_t layer) { return x->pool[layer].group; }
uint32_t vy_experts_slots(const struct vy_experts *x, uint32_t layer) { return x->group[x->pool[layer].group].slots; }
uint64_t vy_experts_bytes(const struct vy_experts *x, uint32_t group) {
    return group < x->groups ? (uint64_t)x->group[group].slots * x->group[group].record : 0;
}

bool vy_experts_place(struct vy_experts *x, uint32_t group, uint8_t *memory, uint64_t bytes) {
    struct group *g = &x->group[group];
    g->memory = memory;
    g->all = (uint32_t)(bytes / g->record);
    free(g->holds);
    if (!(g->holds = malloc((g->all + 1) * sizeof *g->holds)) || g->all < g->slots) return false;
    for (uint32_t i = 0; i < g->all; i++) g->holds[i] = i < g->slots ? EMPTY : CLOSED;
    return true;
}

void vy_experts_keep(struct vy_experts *x, uint32_t group, uint64_t from, uint64_t bytes) {
    struct group *g = &x->group[group];
    for (uint32_t i = g->slots; i < g->all; i++)
        if ((uint64_t)i * g->record < from + bytes && from < (uint64_t)(i + 1) * g->record) g->holds[i] = KEPT;
}

void vy_experts_spare(struct vy_experts *x, uint8_t *a, uint8_t *b, uint64_t bytes) {
    x->spare[0].memory = a;
    x->spare[1].memory = b;
    x->spare_bytes = bytes;
}

static uint64_t offset_of(const struct vy_experts *x, uint32_t layer, uint32_t expert) {
    const struct vy_expert_layer *e = &x->head->layer[layer];
    uint32_t place = 0;
    while (place < VY_EXPERTS - 1 && e->order[place] != expert) place++;
    return e->offset + (uint64_t)place * e->record;
}

static uint32_t content(const struct vy_expert_layer *e) { return e->bytes[0] + e->bytes[1] + e->bytes[2]; }

bool vy_experts_load(struct vy_experts *x) {
    struct ticket t = {0};
    uint32_t next[VY_EXPERT_LAYERS] = {0};
    for (uint32_t l = 0; l < x->layers; l++) {
        struct pool *p = &x->pool[l];
        struct group *g = &x->group[p->group];
        const struct vy_expert_layer *e = &x->head->layer[l];
        const uint32_t first = next[p->group];
        if (!g->holds) return finish(&t) && false;
        for (uint32_t i = 0; i < p->slots; i++) g->holds[first + i] = (uint16_t)(l * VY_EXPERTS + e->order[i]), p->slot[e->order[i]] = (uint16_t)(first + i);
        next[p->group] += p->here = p->slots;
        submit(x, &t, e->offset, NULL, g->memory + (uint64_t)first * e->record, (uint64_t)p->slots * e->record);
    }
    return finish(&t);
}

static void age(struct pool *p, uint32_t tokens) {
    p->gain *= pow(1 / DECAY, tokens);
    if (p->gain < 1e9) return;
    for (uint32_t e = 0; e < VY_EXPERTS; e++) p->score[e] /= p->gain;
    p->gain = 1;
}

/* Recent uses a token, which compares across layers. */
static double worth(const struct vy_experts *x, uint32_t held) {
    const struct pool *p = &x->pool[held / VY_EXPERTS];
    return p->score[held % VY_EXPERTS] / p->gain;
}

/* The slot for another expert of a layer: an empty one, or the one used least
 * of late. Experts this step needs stay, those of the layer the GPU is busy
 * with too, and other layers keep as many as a batch needs. */
static uint32_t least_used(const struct vy_experts *x, uint32_t layer, bool step, int busy, uint32_t end) {
    const struct group *g = &x->group[x->pool[layer].group];
    double unit[VY_EXPERT_LAYERS], least = 0;
    bool stay[VY_EXPERT_LAYERS];
    uint32_t best = NONE;
    for (uint32_t l = 0; l < x->layers; l++) {
        unit[l] = 1 / x->pool[l].gain;
        stay[l] = l != layer && x->pool[l].here <= x->pool[l].least;
    }
    for (uint32_t i = 0; i < end; i++) {
        const uint32_t held = g->holds[i], l = held / VY_EXPERTS, e = held % VY_EXPERTS;
        if (held == EMPTY) return i;
        if (held >= KEPT || (int)l == busy || (i < g->slots && stay[l])) continue;
        const struct pool *p = &x->pool[l];
        if (step && l == layer && p->mark[e] == p->step) continue;
        const double score = p->score[e] * unit[l];
        if (best == NONE || score < least) best = i, least = score;
    }
    return best;
}

/* Gives a slot to an expert. Its bytes are the caller's business. */
static void give(struct vy_experts *x, uint32_t layer, uint32_t expert, uint32_t at) {
    struct group *g = &x->group[x->pool[layer].group];
    const uint32_t held = g->holds[at];
    if (held < KEPT) {
        x->pool[held / VY_EXPERTS].slot[held % VY_EXPERTS] = NONE;
        if (at < g->slots) x->pool[held / VY_EXPERTS].here--;
    }
    g->holds[at] = (uint16_t)(layer * VY_EXPERTS + expert);
    x->pool[layer].slot[expert] = (uint16_t)at;
    if (at < g->slots) x->pool[layer].here++;
}

/* After a batch, spare experts used more than the least used slots take their
 * place. The GPU has to be done with the layer, but may be busy with another. */
static bool settle(struct vy_experts *x, int busy) {
    const int l = x->settle;
    x->settle = -1;
    if (l < 0 || x->spare[l % 2].layer != l) return true;
    struct spare *s = &x->spare[l % 2];
    struct pool *p = &x->pool[l];
    struct group *g = &x->group[p->group];
    const struct vy_expert_layer *e = &x->head->layer[l];
    struct ticket t = {0};
    bool ok = finish_spare(s);
    for (uint32_t moved = 0; ok && moved < s->count; moved++) {
        uint32_t best = NONE;
        for (uint32_t i = 0; i < s->count; i++)
            if (s->expert[i] != NONE && p->slot[s->expert[i]] == NONE && (best == NONE || p->score[s->expert[i]] > p->score[s->expert[best]])) best = i;
        if (best == NONE) break;
        const uint32_t worst = least_used(x, (uint32_t)l, false, busy, g->slots);
        if (worst == NONE || (g->holds[worst] < KEPT && p->score[s->expert[best]] / p->gain <= 1.1 * worth(x, g->holds[worst]))) break;
        give(x, (uint32_t)l, s->expert[best], worst);
        submit(x, &t, 0, s->memory + (uint64_t)best * e->record, g->memory + (uint64_t)worst * e->record, content(e));
        x->stats.moved++;
    }
    ok = finish(&t) && ok;
    s->layer = -1;
    return ok;
}

/* The caller has seen to it that nobody asks for experts and the GPU is idle. */
bool vy_experts_lend(struct vy_experts *x, bool on) {
    struct ticket t = {0};
    if (x->lent == on) return true;
    bool ok = settle(x, -1);
    vy_experts_quiet(x); /* the spare buffers are part of what is lent */
    for (uint32_t i = 0; i < x->groups; i++) {
        struct group *g = &x->group[i];
        while (!on) { /* those worth it move to slots that stay */
            uint32_t best = NONE;
            for (uint32_t k = g->slots; k < g->all; k++)
                if (g->holds[k] < KEPT && (best == NONE || worth(x, g->holds[k]) > worth(x, g->holds[best]))) best = k;
            if (best == NONE) break;
            const uint32_t held = g->holds[best], l = held / VY_EXPERTS, at = least_used(x, l, false, -1, g->slots);
            if (at == NONE || (g->holds[at] < KEPT && worth(x, held) <= 1.1 * worth(x, g->holds[at]))) {
                x->pool[l].slot[held % VY_EXPERTS] = NONE;
            } else {
                give(x, l, held % VY_EXPERTS, at);
                submit(x, &t, 0, g->memory + (uint64_t)best * g->record, g->memory + (uint64_t)at * g->record, content(&x->head->layer[l]));
                x->stats.moved++;
            }
            g->holds[best] = CLOSED;
        }
        for (uint32_t k = g->slots; k < g->all; k++) if (g->holds[k] != KEPT) g->holds[k] = on ? EMPTY : CLOSED;
    }
    x->lent = on;
    return finish(&t) && ok;
}

static void account(struct vy_experts *x, uint32_t missed, uint64_t bytes, double begin) {
    const double took = now() - begin;
    if (!missed && took < 2e-4) return; /* it may still have waited for what was read ahead */
    x->stats.missed += missed, x->stats.bytes += bytes, x->stats.stalls++;
    x->stats.seconds += took;
    if (took > x->stats.worst) x->stats.worst = took;
}

const struct vy_need *vy_experts_watch(struct vy_experts *x) {
    if (!x->need) x->need = calloc(VY_EXPERT_LAYERS, sizeof(struct vy_need));
    return x->need;
}

bool vy_experts_need(struct vy_experts *x, uint32_t layer, const uint16_t *ids, uint32_t count, uint16_t *slots) {
    const double begin = now();
    struct pool *p = &x->pool[layer];
    struct group *g = &x->group[p->group];
    const struct vy_expert_layer *e = &x->head->layer[layer];
    struct ticket t = {0};
    uint32_t missed = 0;
    if (!settle(x, -1)) return false; /* the GPU waits, it reads no expert now */
    struct vy_need *w = count <= 8 * VY_LIST_TOKENS ? x->need : NULL;
    if (w) {
        w += layer, w->count = count, w->asked = begin;
        memcpy(w->ids, ids, count * sizeof *ids);
        for (uint32_t i = 0; i < VY_EXPERTS; i++) w->here[i] = p->slot[i] != NONE;
    }
    age(p, (count + 7) / 8);
    p->step++;
    for (uint32_t i = 0; i < count; i++) {
        if (ids[i] >= VY_EXPERTS) return false;
        p->mark[ids[i]] = p->step;
        p->score[ids[i]] += (1 - DECAY) * p->gain;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (p->slot[ids[i]] == NONE) {
            const uint32_t at = least_used(x, layer, true, -1, g->all);
            if (at == NONE) { finish(&t); return false; }
            give(x, layer, ids[i], at);
            submit(x, &t, offset_of(x, layer, ids[i]), NULL, g->memory + (uint64_t)at * e->record, content(e));
            missed++;
        }
        slots[i] = p->slot[ids[i]];
    }
    x->stats.asked += count;
    const bool ok = finish(&t);
    account(x, missed, (uint64_t)missed * content(e), begin);
    if (w) w->answered = now();
    return ok;
}

static void call_off(struct vy_experts *x, struct spare *s, const uint32_t uses[VY_EXPERTS]);

/* Empties a spare buffer for another layer. */
static bool take_spare(struct vy_experts *x, struct spare *s, uint32_t layer) {
    static const uint32_t none[VY_EXPERTS];
    call_off(x, s, none); /* what a layer never asked for need not be waited for */
    const bool ok = finish_spare(s);
    s->layer = (int)layer, s->count = 0;
    s->room = (uint32_t)(x->spare_bytes / x->head->layer[layer].record);
    if (s->room > VY_EXPERTS) s->room = VY_EXPERTS;
    return ok;
}

/* Reads an expert into a spare buffer and returns its place there, or NONE. */
static uint32_t fetch(struct vy_experts *x, struct spare *s, uint32_t expert) {
    const struct vy_expert_layer *e = &x->head->layer[s->layer];
    uint32_t at = s->count;
    if (at < s->room) s->count++;
    else for (at = 0; at < s->count && s->expert[at] != NONE; at++) {}
    if (at >= s->room) return NONE;
    finish(&s->ticket[at]); /* a part of what was called off may still arrive */
    s->expert[at] = (uint16_t)expert;
    submit(x, &s->ticket[at], offset_of(x, (uint32_t)s->layer, expert), NULL, s->memory + (uint64_t)at * e->record, content(e));
    return at;
}

/* Calls off what was read ahead in vain and has not begun. */
static void call_off(struct vy_experts *x, struct spare *s, const uint32_t uses[VY_EXPERTS]) {
    pthread_mutex_lock(&x->mu);
    uint32_t to = x->head_at;
    for (uint32_t i = x->head_at; i != x->tail; i++) {
        const struct part p = x->queue[i % QUEUE];
        const ptrdiff_t at = p.ticket >= s->ticket && p.ticket < s->ticket + VY_EXPERTS ? p.ticket - s->ticket : -1;
        if (at >= 0 && (s->expert[at] == NONE || !uses[s->expert[at]])) {
            if (s->expert[at] != NONE) s->expert[at] = NONE, x->stats.ahead--;
            atomic_fetch_sub(&p.ticket->left, 1);
        } else x->queue[to++ % QUEUE] = p;
    }
    x->tail = to;
    pthread_mutex_unlock(&x->mu);
}

bool vy_experts_batch(struct vy_experts *x, uint32_t layer, uint32_t tokens, const uint32_t uses[VY_EXPERTS], uint16_t slots[VY_EXPERTS]) {
    const double begin = now();
    struct pool *p = &x->pool[layer];
    struct spare *s = &x->spare[layer % 2];
    uint32_t missed = 0;
    if (x->lent) { fprintf(stderr, "veyra: a batch while its memory is lent to experts\n"); return false; }
    /* A settled layer has left its spare buffer, so that comes first. */
    if (x->settle >= 0 && x->settle % 2 == (int)layer % 2 && !settle(x, -1)) return false;
    age(p, tokens);
    const double weight = (1 - pow(DECAY, tokens)) / tokens * p->gain;
    if (s->layer != (int)layer) {
        if (!take_spare(x, s, layer)) return false;
    } else call_off(x, s, uses);
    uint16_t in_spare[VY_EXPERTS];
    memset(in_spare, 0xff, sizeof in_spare);
    for (uint32_t i = 0; i < s->count; i++) if (s->expert[i] != NONE) in_spare[s->expert[i]] = (uint16_t)i;
    for (uint32_t e = 0; e < VY_EXPERTS; e++) {
        slots[e] = 0;
        p->score[e] += uses[e] * weight;
        if (!uses[e]) continue;
        x->stats.asked++;
        if (p->slot[e] != NONE) { slots[e] = p->slot[e]; continue; }
        if (in_spare[e] == NONE) {
            in_spare[e] = (uint16_t)fetch(x, s, e);
            if (in_spare[e] == NONE) { fprintf(stderr, "veyra: no room for the experts of layer %u\n", layer); return false; }
            missed++;
        }
        slots[e] = (uint16_t)(x->group[p->group].slots + in_spare[e]);
    }
    bool ok = true;
    for (uint32_t e = 0; e < VY_EXPERTS; e++) if (uses[e] && p->slot[e] == NONE) ok = finish(&s->ticket[in_spare[e]]) && ok;
    account(x, missed, (uint64_t)missed * content(&x->head->layer[layer]), begin);
    return ok;
}

bool vy_experts_after(struct vy_experts *x, uint32_t layer, uint32_t layers, uint32_t tokens) {
    /* The GPU has reached this layer, so it is done with the one before. */
    bool ok = settle(x, (int)layer);
    x->settle = (int)layer;
    const uint32_t next = layer + 1;
    if (tokens <= x->list_tokens || next >= layers || next == x->alone) return ok;
    struct pool *p = &x->pool[next];
    struct spare *s = &x->spare[next % 2];
    ok = take_spare(x, s, next) && ok;
    /* The likeliest first: once the layer has chosen, the rest is called off. */
    uint16_t away[VY_EXPERTS];
    uint32_t n = 0;
    for (uint32_t e = 0; e < VY_EXPERTS; e++) {
        if (p->slot[e] != NONE) continue;
        uint32_t at = n++;
        for (; at && p->score[away[at - 1]] < p->score[e]; at--) away[at] = away[at - 1];
        away[at] = (uint16_t)e;
    }
    for (uint32_t i = 0; i < n && s->count < s->room; i++) fetch(x, s, away[i]), x->stats.ahead++;
    return ok;
}

bool vy_experts_embedding(struct vy_experts *x, const int *tokens, uint32_t count, uint8_t *out) {
    const uint32_t bytes = x->head->embedding_row;
    struct ticket t = {0};
    for (uint32_t i = 0; i < count; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= x->head->embedding_rows) { finish(&t); return false; }
        const uint32_t place = (uint32_t)tokens[i] % x->rows;
        if (x->row_token[place] == tokens[i]) memcpy(out + (size_t)i * bytes, x->row + (size_t)place * bytes, bytes);
        else submit(x, &t, x->head->embedding + (uint64_t)tokens[i] * bytes, NULL, out + (size_t)i * bytes, bytes);
    }
    if (!finish(&t)) return false;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t place = (uint32_t)tokens[i] % x->rows;
        if (x->row_token[place] == tokens[i]) continue;
        memcpy(x->row + (size_t)place * bytes, out + (size_t)i * bytes, bytes);
        x->row_token[place] = tokens[i];
    }
    return true;
}

struct vy_expert_stats vy_experts_stats(struct vy_experts *x, bool reset) {
    const struct vy_expert_stats s = x->stats;
    if (reset) memset(&x->stats, 0, sizeof x->stats);
    return s;
}

static int waiting(struct spare *s) {
    int n = 0;
    for (uint32_t i = 0; i < VY_EXPERTS; i++) n += atomic_load(&s->ticket[i].left);
    return n;
}

void vy_experts_report(struct vy_experts *x, FILE *to) {
    const uint64_t t = (uint64_t)(now() * 1e6);
    uint64_t longest = 0, at = 0;
    int busy = 0;
    for (int i = 0; i < x->threads; i++) {
        const uint64_t since = atomic_load(&x->reader[i].since);
        if (!since) continue;
        busy++;
        if (t > since && t - since > longest) longest = t - since, at = atomic_load(&x->reader[i].at);
    }
    fprintf(to, "veyra: %d of %d readers at work, the longest for %.1f ms at %llu; %u parts queued; the spare buffers wait for %d and %d\n",
            busy, x->threads, longest * 1e-3, (unsigned long long)at, x->tail - x->head_at, waiting(&x->spare[0]), waiting(&x->spare[1]));
}

/* The post. */

struct question { uint16_t layer, tokens; uint32_t number; };
struct vy_pager {
    struct vy_experts *x;
    volatile uint32_t *mail;
    uint32_t layers;
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t wake;
    bool asleep;
    atomic_bool stop, failed;
    atomic_uint asked, answered;
    _Atomic(const char *) doing; /* for the report */
    _Atomic uint64_t since;
    struct question question[VY_LETTERS];
};

static void doing(struct vy_pager *p, const char *what) {
    atomic_store_explicit(&p->since, (uint64_t)(now() * 1e6), memory_order_relaxed);
    atomic_store_explicit(&p->doing, what, memory_order_relaxed);
}

static bool serve(struct vy_pager *p, const struct question *q, volatile uint32_t *letter) {
    const bool list = q->tokens <= p->x->list_tokens;
    const uint32_t n = list ? 8 * q->tokens : VY_EXPERTS, tag = q->number << 16;
    uint16_t ids[8 * VY_LIST_TOKENS], slots[VY_EXPERTS] = {0};
    uint32_t uses[VY_EXPERTS], v;
    doing(p, "waiting for the question");
    for (uint32_t i = 0; i < n; i++) {
        while (((v = letter[i]) & 0xffff0000u) != tag) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return false;
            __builtin_ia32_pause();
        }
        if (list) ids[i] = (uint16_t)v;
        else uses[i] = v & 0xffffu;
    }
    /* The GPU gets an answer whatever happens: it is waiting. */
    bool ok = !atomic_load(&p->failed);
    doing(p, "getting experts");
    ok = ok && (list ? vy_experts_need(p->x, q->layer, ids, n, slots) : vy_experts_batch(p->x, q->layer, q->tokens, uses, slots));
    __builtin_ia32_sfence(); /* the experts first */
    for (uint32_t i = 0; i < n; i++) letter[VY_LETTER_ANSWER + i] = tag | (ok ? slots[i] : 0);
    __builtin_ia32_sfence();
    doing(p, "reading ahead");
    /* A prompt's last layer runs for its last token alone, so nothing is read
     * ahead for it, nor for a draft layer behind it. */
    const uint32_t layers = p->x->alone < p->layers ? p->x->alone : p->layers;
    return ok && vy_experts_after(p->x, q->layer, list ? layers : layers - 1, q->tokens);
}

static void *pager_main(void *arg) {
    struct vy_pager *p = arg;
    while (!atomic_load(&p->stop)) {
        const uint32_t i = atomic_load_explicit(&p->answered, memory_order_relaxed);
        if (i == atomic_load(&p->asked)) {
            doing(p, "idle");
            pthread_mutex_lock(&p->mu);
            p->asleep = true;
            while (!atomic_load(&p->stop) && i == atomic_load(&p->asked)) pthread_cond_wait(&p->wake, &p->mu);
            p->asleep = false;
            pthread_mutex_unlock(&p->mu);
            continue;
        }
        const struct question q = p->question[i % VY_LETTERS];
        if (!serve(p, &q, p->mail + i % VY_LETTERS * VY_LETTER)) atomic_store(&p->failed, true);
        atomic_store_explicit(&p->answered, i + 1, memory_order_release);
    }
    return NULL;
}

struct vy_pager *vy_pager_start(struct vy_experts *x, volatile uint32_t *mail, uint32_t layers) {
    struct vy_pager *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->x = x, p->mail = mail, p->layers = layers;
    doing(p, "idle");
    for (uint32_t i = 0; i < VY_MAIL_WORDS; i++) mail[i] = 0;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->wake, NULL);
    const int error = pthread_create(&p->thread, NULL, pager_main, p);
    if (error) {
        fprintf(stderr, "veyra: no thread for the experts: %s\n", strerror(error));
        free(p);
        return NULL;
    }
    return p;
}

void vy_pager_stop(struct vy_pager *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    atomic_store(&p->stop, true);
    pthread_cond_signal(&p->wake);
    pthread_mutex_unlock(&p->mu);
    pthread_join(p->thread, NULL);
    free(p);
}

bool vy_pager_ask(struct vy_pager *p, uint32_t layer, uint32_t tokens, uint32_t *at, uint32_t *number) {
    const uint32_t i = atomic_load_explicit(&p->asked, memory_order_relaxed);
    if (atomic_load(&p->failed) || !tokens || tokens > 4096 || vy_pager_behind(p) >= VY_LETTERS - 1) return false;
    *at = i % VY_LETTERS * VY_LETTER;
    *number = i % 65535 + 1; /* never the 0 of an empty letter */
    pthread_mutex_lock(&p->mu);
    p->question[i % VY_LETTERS] = (struct question){(uint16_t)layer, (uint16_t)tokens, *number};
    atomic_store(&p->asked, i + 1);
    if (p->asleep) pthread_cond_signal(&p->wake);
    pthread_mutex_unlock(&p->mu);
    return true;
}

void vy_pager_report(const struct vy_pager *p, FILE *to) {
    const uint32_t i = atomic_load(&p->answered), n = atomic_load(&p->asked);
    const struct question *q = &p->question[i % VY_LETTERS];
    fprintf(to, "veyra: the pager is %s for %.1f ms, %u questions behind, the next of layer %u with %u tokens; failed %d, late %u\n",
            atomic_load(&p->doing), now() * 1e3 - atomic_load(&p->since) * 1e-3, n - i, q->layer, q->tokens, atomic_load(&p->failed),
            p->mail[VY_MAIL_DEAD]);
    vy_experts_report(p->x, to);
}

uint32_t vy_pager_behind(const struct vy_pager *p) { return atomic_load(&p->asked) - atomic_load(&p->answered); }

bool vy_pager_ok(const struct vy_pager *p) { return !atomic_load(&p->failed) && !p->mail[VY_MAIL_DEAD]; }
