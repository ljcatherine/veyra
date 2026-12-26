/* See vy_table.h. SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vy_table.h"
#include "vy_port.h"

#include <errno.h>
#include <fcntl.h>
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

enum { BLOCK = 4096, PIECES = 512, THREADS_MAX = 128, CACHE = 1 << 16, STACK = 128 << 10 };

struct job { uint64_t block; uint32_t first, count; }; /* rows order[first .. first + count) start in this block */

struct vy_table {
    int fd[PIECES], pieces, threads;
    uint64_t piece, size;
    pthread_t thread[THREADS_MAX];
    void *stacks;
    pthread_mutex_t mu;
    pthread_cond_t wake, done;
    int asked, busy; /* threads to take part in this call, and those not done with it */
    bool stop;
    /* the call being served */
    const uint64_t *offsets;
    uint32_t bytes, jobs, *order;
    uint8_t *out;
    struct job *job;
    uint32_t room;
    atomic_uint next;
    atomic_bool failed;
    /* the last rows used, each in the one place its offset gives */
    uint64_t *key;
    uint8_t *kept;
    uint32_t kept_bytes;
    struct vy_table_stats stats;
};

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void piece_name(char *to, size_t room, const char *path, int i) { snprintf(to, room, "%s/part-%03d", path, i); }

int vy_pieces_open(const char *path, uint64_t *size) {
    struct stat st;
    char name[1024];
    int fd = -1;
    *size = 0;
    if (stat(path, &st)) return -1;
    if (!S_ISDIR(st.st_mode)) {
        *size = (uint64_t)st.st_size;
        return open(path, O_RDONLY);
    }
    for (int i = 0; i < PIECES; i++) {
        piece_name(name, sizeof name, path, i);
        if (stat(name, &st)) break;
        if (i == 0) fd = open(name, O_RDONLY);
        *size += (uint64_t)st.st_size;
    }
    if (fd < 0) errno = ENOENT;
    return fd;
}

/* One read of whole blocks, past the file cache where the system allows it. */
static bool read_blocks(const struct vy_table *t, uint8_t *to, uint64_t at, uint64_t bytes) {
    while (bytes) {
        int i = (int)(at / t->piece);
        if (i >= t->pieces) return at >= t->size; /* the rest of the last block */
        /* A read past the cache must be of whole blocks, also at the end of the file. */
        uint64_t in = at % t->piece, n = i + 1 < t->pieces && t->piece - in < bytes ? t->piece - in : bytes;
        ssize_t got = pread(t->fd[i], to, (size_t)n, (off_t)in);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) return false;
        if ((uint64_t)got < n) return at + (uint64_t)got >= t->size;
        to += got, at += (uint64_t)got, bytes -= (uint64_t)got;
    }
    return true;
}

static void work(struct vy_table *t, uint8_t *buffer) {
    for (;;) {
        uint32_t i = atomic_fetch_add_explicit(&t->next, 1, memory_order_relaxed);
        if (i >= t->jobs) return;
        const struct job *j = &t->job[i];
        const uint64_t last = t->offsets[t->order[j->first + j->count - 1]] + t->bytes;
        const uint64_t span = (last - j->block + BLOCK - 1) / BLOCK * BLOCK;
        if (!read_blocks(t, buffer, j->block, span)) { atomic_store(&t->failed, true); continue; }
        for (uint32_t k = j->first; k < j->first + j->count; k++)
            memcpy(t->out + (uint64_t)t->order[k] * t->bytes, buffer + (t->offsets[t->order[k]] - j->block), t->bytes);
    }
}

static void *thread_main(void *arg) {
    struct vy_table *t = arg;
    void *buffer = NULL;
    if (posix_memalign(&buffer, 1 << 14, 1 << 14)) buffer = NULL;
    pthread_mutex_lock(&t->mu);
    for (;;) {
        while (!t->stop && !t->asked) pthread_cond_wait(&t->wake, &t->mu);
        if (t->stop) break;
        t->asked--;
        pthread_mutex_unlock(&t->mu);
        if (buffer) work(t, buffer);
        else atomic_store(&t->failed, true);
        pthread_mutex_lock(&t->mu);
        if (--t->busy == 0) pthread_cond_signal(&t->done);
    }
    pthread_mutex_unlock(&t->mu);
    vy_free_aligned(buffer);
    return NULL;
}

static struct vy_table *last;

struct vy_table *vy_table_open(const char *path) {
    struct vy_table *t = calloc(1, sizeof *t);
    struct stat st;
    char name[1024];
    if (!t || stat(path, &st)) { free(t); return NULL; }
    const bool folder = S_ISDIR(st.st_mode);
    for (; t->pieces < (folder ? PIECES : 1); t->pieces++) {
        if (folder) piece_name(name, sizeof name, path, t->pieces);
        else snprintf(name, sizeof name, "%s", path);
        int fd = open(name, O_RDONLY | O_DIRECT);
        if (fd < 0 && errno != ENOENT) fd = open(name, O_RDONLY);
        if (fd < 0) break;
        t->fd[t->pieces] = fd;
        if (fstat(fd, &st) || (t->pieces && (t->size != t->piece * (uint64_t)t->pieces || t->piece % BLOCK))) { /* a short piece before the last */
            fprintf(stderr, "veyra: %s does not follow the piece before it\n", name);
            t->pieces++;
            vy_table_close(t);
            return NULL;
        }
        if (!t->pieces) t->piece = (uint64_t)st.st_size;
        t->size += (uint64_t)st.st_size;
    }
    const char *want = getenv("VEYRA_TABLE_THREADS");
    int threads = want ? atoi(want) : getenv("VEYRA_EXPERTS") ? 24 : 64; /* a title cannot have many more than 64 in all */
    if (threads < 1) threads = 1;
    if (threads > THREADS_MAX) threads = THREADS_MAX;
    pthread_mutex_init(&t->mu, NULL);
    pthread_cond_init(&t->wake, NULL);
    pthread_cond_init(&t->done, NULL);
    /* Stacks of their own, or the console gives every thread 2 MiB. */
    int error = posix_memalign(&t->stacks, 1 << 14, (size_t)threads * STACK);
    if (error) t->stacks = NULL;
    for (; t->pieces && t->piece >= BLOCK && t->threads < threads && !error; t->threads += !error) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        error = pthread_attr_setstack(&attr, (uint8_t *)t->stacks + (size_t)t->threads * STACK, STACK);
        if (!error) error = pthread_create(&t->thread[t->threads], &attr, thread_main, t);
        pthread_attr_destroy(&attr);
    }
    if (error) fprintf(stderr, "veyra: %d of %d threads for the table: %s\n", t->threads, threads, strerror(error));
    if (!t->threads) { vy_table_close(t); return NULL; }
    return last = t;
}

void vy_table_close(struct vy_table *t) {
    if (!t) return;
    if (last == t) last = NULL;
    if (t->threads) {
        pthread_mutex_lock(&t->mu);
        t->stop = true;
        pthread_cond_broadcast(&t->wake);
        pthread_mutex_unlock(&t->mu);
        for (int i = 0; i < t->threads; i++) pthread_join(t->thread[i], NULL);
    }
    for (int i = 0; i < t->pieces; i++) close(t->fd[i]);
    vy_free_aligned(t->stacks);
    free(t->order);
    free(t->job);
    free(t->key);
    free(t->kept);
    free(t);
}

static const uint64_t *sort_key; /* calls take turns */
static pthread_mutex_t turn = PTHREAD_MUTEX_INITIALIZER;
static int by_offset(const void *a, const void *b) {
    uint64_t x = sort_key[*(const uint32_t *)a], y = sort_key[*(const uint32_t *)b];
    return (x > y) - (x < y);
}

static uint32_t place(uint64_t offset) { return (uint32_t)(offset * 0x9e3779b97f4a7c15ull >> 48); }

static bool table_read(struct vy_table *t, const uint64_t *offsets, uint32_t count, uint32_t bytes, uint8_t *out) {
    if (!count) return true;
    if (!bytes || bytes > BLOCK) return false;
    const double begin = now();
    if (t->room < count) {
        free(t->order);
        free(t->job);
        t->order = malloc(count * sizeof *t->order);
        t->job = malloc(count * sizeof *t->job);
        t->room = t->order && t->job ? count : 0;
        if (!t->room) return false;
    }
    if (t->kept_bytes != bytes) {
        free(t->key);
        free(t->kept);
        t->key = calloc(CACHE, sizeof *t->key); /* offset + 1; 0 is empty */
        t->kept = malloc((size_t)CACHE * bytes);
        t->kept_bytes = t->key && t->kept ? bytes : 0;
    }
    uint32_t missing = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i] > t->size || bytes > t->size - offsets[i]) return false;
        uint32_t p = place(offsets[i]);
        if (t->kept_bytes && t->key[p] == offsets[i] + 1) memcpy(out + (uint64_t)i * bytes, t->kept + (size_t)p * bytes, bytes);
        else t->order[missing++] = i;
    }
    t->stats.rows += count, t->stats.cached += count - missing;
    bool ok = true;
    if (missing) {
        sort_key = offsets;
        qsort(t->order, missing, sizeof *t->order, by_offset);
        /* Rows that start in one block come with one read. */
        t->jobs = 0;
        for (uint32_t i = 0; i < missing; i++) {
            uint64_t block = offsets[t->order[i]] / BLOCK * BLOCK;
            if (t->jobs && t->job[t->jobs - 1].block == block) t->job[t->jobs - 1].count++;
            else t->job[t->jobs++] = (struct job){block, i, 1};
        }
        t->offsets = offsets, t->bytes = bytes, t->out = out;
        atomic_store(&t->next, 0);
        atomic_store(&t->failed, false);
        t->stats.reads += t->jobs;
        pthread_mutex_lock(&t->mu);
        t->asked = t->busy = t->jobs < (uint32_t)t->threads ? (int)t->jobs : t->threads;
        for (int i = 0; i < t->busy; i++) pthread_cond_signal(&t->wake);
        while (t->busy) pthread_cond_wait(&t->done, &t->mu);
        pthread_mutex_unlock(&t->mu);
        ok = !atomic_load(&t->failed);
        for (uint32_t k = 0; ok && t->kept_bytes && k < missing; k++) {
            uint32_t i = t->order[k], p = place(offsets[i]);
            t->key[p] = offsets[i] + 1;
            memcpy(t->kept + (size_t)p * bytes, out + (uint64_t)i * bytes, bytes);
        }
    }
    t->stats.seconds += now() - begin;
    return ok;
}

bool vy_table_read(struct vy_table *t, const uint64_t *offsets, uint32_t count, uint32_t bytes, uint8_t *out) {
    pthread_mutex_lock(&turn);
    bool ok = table_read(t, offsets, count, bytes, out);
    pthread_mutex_unlock(&turn);
    return ok;
}

struct vy_table_stats vy_table_stats(const struct vy_table *t) { return t->stats; }
struct vy_table_stats vy_table_last(void) { return last ? last->stats : (struct vy_table_stats){0}; }
