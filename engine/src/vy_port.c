/* The engine's model loader for the PS5 (and Linux): see vy_port.h.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "vy_port.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifdef __PROSPERO__
#include <ps5platform/kernel.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

enum { PAGE = 0x4000, MODELS = 4, THREADS_MAX = 12 };

static struct model {
    uint8_t *base;
    uint64_t size;
    int fd;
    uint8_t *loaded; /* a bit for each page that has memory and its bytes */
} models[MODELS];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t io_bytes;
enum { ROWS = 2048, ROW_BYTES = 16384 };
static struct { const uint8_t *key[ROWS]; uint8_t *data; } rows; /* see vy_model_row */
static double io_seconds;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static struct model *model_of(const void *p) {
    for (int i = 0; i < MODELS; i++) {
        const uint8_t *b = models[i].base;
        if (b && (const uint8_t *)p >= b && (const uint8_t *)p < b + models[i].size) return &models[i];
    }
    return NULL;
}

static uint64_t env_u64(const char *name, uint64_t fallback) {
    const char *s = getenv(name);
    uint64_t v = s && *s ? strtoull(s, NULL, 10) : 0;
    return v ? v : fallback;
}

static bool read_all(int fd, void *dst, uint64_t bytes, uint64_t offset) {
    uint8_t *p = dst;
    while (bytes) {
        ssize_t n = pread(fd, p, bytes > (64u << 20) ? 64u << 20 : (size_t)bytes, (off_t)offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            fprintf(stderr, "veyra: reading the model at %llu failed: %s\n", (unsigned long long)offset, n ? strerror(errno) : "end of file");
            return false;
        }
        p += n, offset += (uint64_t)n, bytes -= (uint64_t)n;
    }
    return true;
}

/* ---------------------------------------------------------- address space */

static uint8_t *reserve(uint64_t bytes) {
#ifdef __PROSPERO__
    void *at = NULL;
    int32_t rc = sceKernelReserveVirtualRange(&at, bytes, 0, 2u << 20);
    if (rc) fprintf(stderr, "veyra: reserving %.2f GiB of addresses failed: 0x%08x\n", bytes / 1073741824.0, rc);
    return rc ? NULL : at;
#else
    void *at = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return at == MAP_FAILED ? NULL : at;
#endif
}

#ifdef __PROSPERO__
/* Small ranges share direct memory blocks, which come in 64 KiB units. */
static struct { int64_t start; uint64_t bytes; } blocks[4096];
static unsigned block_count;
static int64_t slab_at;
static uint64_t slab_left;
#endif

static bool commit(uint8_t *at, uint64_t bytes) {
#ifdef __PROSPERO__
    if (slab_left < bytes) {
        uint64_t want = bytes > (2u << 20) ? (bytes + 0xffff) & ~(uint64_t)0xffff : 2u << 20;
        int64_t start = -1;
        if (block_count == sizeof blocks / sizeof *blocks ||
            sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), want, PS5_KERNEL_DIRECT_ALIGNMENT,
                                          PS5_KERNEL_DIRECT_TYPE_CPU, &start)) {
            fprintf(stderr, "veyra: no direct memory for %llu bytes of the model\n", (unsigned long long)want);
            return false;
        }
        blocks[block_count].start = start;
        blocks[block_count++].bytes = want;
        slab_at = start, slab_left = want;
    }
    void *mapped = at;
    int32_t rc = sceKernelMapDirectMemory(&mapped, bytes, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                          PS5_KERNEL_MAP_FIXED, slab_at, PAGE);
    if (rc || mapped != at) {
        fprintf(stderr, "veyra: mapping %llu bytes of the model failed: 0x%08x\n", (unsigned long long)bytes, rc);
        return false;
    }
    slab_at += (int64_t)bytes, slab_left -= bytes;
    return true;
#else
    return mprotect(at, bytes, PROT_READ | PROT_WRITE) == 0;
#endif
}

static _Thread_local bool header_only;
void vy_model_header_only(bool on) { header_only = on; }

const uint8_t *vy_model_reserve(int fd, uint64_t size) {
    if (header_only) {
        uint64_t header = vy_gguf_header_bytes(fd);
        if (header && header < size) size = header;
    }
    pthread_mutex_lock(&mu);
    struct model *m = NULL;
    for (int i = 0; i < MODELS && !m; i++) if (!models[i].base) m = &models[i];
    const uint64_t span = (size + PAGE - 1) & ~(uint64_t)(PAGE - 1);
    uint8_t *loaded = m ? calloc(1, span / PAGE / 8 + 1) : NULL;
    uint8_t *base = loaded ? reserve(span) : NULL;
    if (base) *m = (struct model){base, size, fd, loaded};
    else free(loaded);
    pthread_mutex_unlock(&mu);
    return base;
}

void vy_model_release(const uint8_t *base) {
    pthread_mutex_lock(&mu);
    struct model *m = base ? model_of(base) : NULL;
    memset(rows.key, 0, sizeof rows.key); /* another model may get the same addresses */
    if (m) {
        const uint64_t span = (m->size + PAGE - 1) & ~(uint64_t)(PAGE - 1);
        free(m->loaded);
#ifdef __PROSPERO__
        sceKernelMunmap(m->base, span);
#else
        munmap(m->base, span);
#endif
        memset(m, 0, sizeof *m);
    }
#ifdef __PROSPERO__
    bool any = false;
    for (int i = 0; i < MODELS; i++) any |= models[i].base != NULL;
    if (!any) { /* the blocks are shared by all models */
        while (block_count) block_count--, sceKernelReleaseDirectMemory(blocks[block_count].start, blocks[block_count].bytes);
        slab_left = 0;
    }
#endif
    pthread_mutex_unlock(&mu);
}

bool vy_model_owns(const void *p) { return model_of(p) != NULL; }

bool vy_model_reserved_mode(void) {
#ifdef __PROSPERO__
    return true;
#else
    return env_u64("VEYRA_RESERVE", 0) != 0;
#endif
}

int vy_madvise(void *p, size_t bytes, int advice) { return vy_model_owns(p) ? 0 : madvise(p, bytes, advice); }
int vy_mprotect(void *p, size_t bytes, int protection) { return vy_model_owns(p) ? 0 : mprotect(p, bytes, protection); }
int vy_munmap(void *p, size_t bytes) {
    if (!vy_model_owns(p)) return munmap(p, bytes);
    vy_model_release(p);
    return 0;
}

#ifdef __PROSPERO__
int vy_mkstemp(char *path) {
    static unsigned count;
    const size_t n = strlen(path);
    if (n < 6 || strcmp(path + n - 6, "XXXXXX")) { errno = EINVAL; return -1; }
    for (int tries = 0; tries < 1000; tries++) {
        char end[7];
        snprintf(end, sizeof end, "%06x", (__atomic_add_fetch(&count, 1, __ATOMIC_RELAXED) * 7919u ^ (unsigned)getpid() << 4) & 0xffffff);
        memcpy(path + n - 6, end, 6);
        const int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0 || errno != EEXIST) return fd;
    }
    return -1;
}
#endif

bool vy_model_need(const void *p, uint64_t bytes) {
    struct model *m = model_of(p);
    if (!m || bytes == 0) return true;
    uint64_t off = (uint64_t)((const uint8_t *)p - m->base);
    uint64_t first = off / PAGE, last = (off + bytes - 1) / PAGE;
    uint64_t have_all = first;
    while (have_all <= last && __atomic_load_n(&m->loaded[have_all / 8], __ATOMIC_ACQUIRE) >> (have_all % 8) & 1) have_all++;
    if (have_all > last) return true;
    bool ok = true;
    pthread_mutex_lock(&mu);
    for (uint64_t i = first; ok && i <= last;) {
        if (m->loaded[i / 8] >> (i % 8) & 1) { i++; continue; }
        uint64_t end = i;
        while (end <= last && !(m->loaded[end / 8] >> (end % 8) & 1)) end++;
        uint64_t at = i * PAGE, span = (end - i) * PAGE, have = span < m->size - at ? span : m->size - at;
        double t = now();
        ok = commit(m->base + at, span) && read_all(m->fd, m->base + at, have, at);
        io_bytes += have, io_seconds += now() - t;
        for (; ok && i < end; i++) __atomic_fetch_or(&m->loaded[i / 8], (uint8_t)(1u << (i % 8)), __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

/* ------------------------------------------------------------------- rows */

bool vy_model_row(void *dst, const void *src, uint64_t bytes) {
    struct model *m = model_of(src);
    if (!m) { memcpy(dst, src, bytes); return true; }
    uint64_t off = (uint64_t)((const uint8_t *)src - m->base), first = off / PAGE, last = (off + bytes - 1) / PAGE;
    while (first <= last && __atomic_load_n(&m->loaded[first / 8], __ATOMIC_ACQUIRE) >> (first % 8) & 1) first++;
    if (first > last) { memcpy(dst, src, bytes); return true; }
    if (bytes > ROW_BYTES) return read_all(m->fd, dst, bytes, off);
    pthread_mutex_lock(&mu);
    if (!rows.data) rows.data = malloc((size_t)ROWS * ROW_BYTES);
    uint64_t slot = off / bytes * 0x9e3779b97f4a7c15ull >> 53;
    uint8_t *at = rows.data ? rows.data + slot * ROW_BYTES : dst;
    bool ok = rows.data && rows.key[slot] == src;
    if (!ok) {
        double t = now();
        rows.key[slot] = NULL;
        ok = read_all(m->fd, at, bytes, off);
        if (ok && rows.data) rows.key[slot] = src;
        io_bytes += bytes, io_seconds += now() - t;
    }
    if (ok && at != dst) memcpy(dst, at, bytes);
    pthread_mutex_unlock(&mu);
    return ok;
}

/* ----------------------------------------------------------------- header */

struct scan { int fd; uint64_t at, begin, end; bool bad; uint8_t buf[1 << 16]; };

static void scan_get(struct scan *s, void *dst, uint64_t n) {
    if (s->bad) return;
    if (s->at < s->begin || s->at + n > s->end) {
        ssize_t got = pread(s->fd, s->buf, sizeof s->buf, (off_t)s->at);
        s->begin = s->at, s->end = s->at + (got > 0 ? (uint64_t)got : 0);
        if (s->at + n > s->end) { s->bad = true; return; }
    }
    memcpy(dst, s->buf + (s->at - s->begin), n);
    s->at += n;
}
static uint32_t scan_u32(struct scan *s) { uint32_t v = 0; scan_get(s, &v, 4); return v; }
static uint64_t scan_u64(struct scan *s) { uint64_t v = 0; scan_get(s, &v, 8); return v; }

static void scan_skip(struct scan *s, uint64_t n) { s->at += n; }

static void scan_value(struct scan *s, uint32_t type, int depth) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) scan_skip(s, scan_u64(s));
    else if (type == 9 && depth < 4) {
        uint32_t of = scan_u32(s);
        uint64_t n = scan_u64(s);
        if (of < 13 && size[of]) s->at += n * size[of];
        else while (n-- && !s->bad) scan_value(s, of, depth + 1);
    } else if (type < 13 && size[type]) s->at += size[type];
    else s->bad = true;
}

uint64_t vy_gguf_header_bytes(int fd) {
    struct scan *s = calloc(1, sizeof *s);
    if (!s) return 0;
    s->fd = fd;
    if (scan_u32(s) != 0x46554747u || scan_u32(s) != 3) s->bad = true;
    uint64_t tensors = scan_u64(s), pairs = scan_u64(s);
    while (pairs-- && !s->bad) { scan_skip(s, scan_u64(s)); scan_value(s, scan_u32(s), 0); }
    while (tensors-- && !s->bad) {
        scan_skip(s, scan_u64(s));
        uint32_t dims = scan_u32(s);
        if (dims > 8) s->bad = true;
        s->at += dims * 8ull + 12;
    }
    uint64_t end = s->bad ? 0 : s->at;
    free(s);
    return end;
}

/* ------------------------------------------------------------------- copy */

struct copy { uint8_t *dst; int fd; uint64_t offset, bytes, chunk, next; bool failed; };

static void *copy_main(void *arg) {
    struct copy *c = arg;
    uint8_t *stage = NULL;
    if (posix_memalign((void **)&stage, 1u << 16, c->chunk)) stage = NULL;
    for (;;) {
        uint64_t at = __atomic_fetch_add(&c->next, c->chunk, __ATOMIC_RELAXED);
        if (at >= c->bytes || __atomic_load_n(&c->failed, __ATOMIC_RELAXED)) break;
        uint64_t n = c->bytes - at < c->chunk ? c->bytes - at : c->chunk;
        if (!stage || !read_all(c->fd, stage, n, c->offset + at)) __atomic_store_n(&c->failed, true, __ATOMIC_RELAXED);
        else memcpy(c->dst + at, stage, n);
    }
    vy_free_aligned(stage);
    return NULL;
}

bool vy_model_copy(void *dst, const void *src, uint64_t bytes) {
    struct model *m = model_of(src);
    if (!m) { memcpy(dst, src, bytes); return true; }
    double t = now();
    struct copy c = {.dst = dst, .fd = m->fd, .offset = (uint64_t)((const uint8_t *)src - m->base), .bytes = bytes,
                     .chunk = env_u64("VEYRA_LOAD_CHUNK_KB", 4096) << 10};
    uint64_t threads = env_u64("VEYRA_LOAD_THREADS", 4), parts = (bytes + c.chunk - 1) / c.chunk;
    if (threads > THREADS_MAX) threads = THREADS_MAX;
    if (threads > parts) threads = parts;
    if (bytes < c.chunk) c.chunk = bytes ? bytes : 1;
    pthread_t id[THREADS_MAX];
    uint64_t started = 0;
    while (started + 1 < threads && pthread_create(&id[started], NULL, copy_main, &c) == 0) started++;
    copy_main(&c);
    while (started) pthread_join(id[--started], NULL);
    io_bytes += bytes, io_seconds += now() - t;
    return !c.failed;
}

void vy_model_io_stats(uint64_t *bytes, double *seconds) { *bytes = io_bytes, *seconds = io_seconds; }

static FILE *trace_file;
static pthread_once_t trace_once = PTHREAD_ONCE_INIT;
static void trace_open(void) {
    const char *path = getenv("VEYRA_ROUTE_TRACE");
    if (path && *path && !(trace_file = fopen(path, "ab"))) fprintf(stderr, "veyra: cannot write %s\n", path);
}
#ifdef __PROSPERO__
int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment, int64_t *address, size_t *size);
/* The pool is one block until something fragments it. */
static uint64_t free_between(int64_t from, int64_t to, uint64_t *largest) {
    /* The system only tells the largest free block of a range, so look on both sides of it. */
    int64_t at = 0;
    size_t size = 0;
    if (to - from < 1 << 20 || sceKernelAvailableDirectMemorySize(from, to, 1u << 16, &at, &size) || !size) return 0;
    if (largest && size > *largest) *largest = size;
    return size + free_between(from, at, NULL) + free_between(at + (int64_t)size, to, NULL);
}

uint64_t vy_free_memory(uint64_t *largest) {
    if (largest) *largest = 0;
    return free_between(0, (int64_t)sceKernelGetDirectMemorySize(), largest);
}

/* The title's heap is a few arenas of dlmalloc, which nobody but heap.c of the platform library knows. It has no call to
 * give back what was freed, so the link brings every arena past here as it is made (--wrap=create_mspace). */
void *__real_create_mspace(size_t capacity, int locked);
int mspace_trim(void *space, size_t pad);
int mspace_mallopt(int what, int value);
static void *arenas[16];
static unsigned arena_count;
void *__wrap_create_mspace(size_t capacity, int locked);
void *__wrap_create_mspace(size_t capacity, int locked) {
    /* An arena takes 4 MiB at a time, not 16: what is left in a piece keeps all of it, and there are eight arenas. */
    mspace_mallopt(-2 /* M_GRANULARITY */, 4 << 20);
    mspace_mallopt(-1 /* M_TRIM_THRESHOLD */, 16 << 20);
    void *space = __real_create_mspace(capacity, locked);
    const unsigned i = space ? __atomic_fetch_add(&arena_count, 1, __ATOMIC_RELAXED) : 16;
    if (i < 16) __atomic_store_n(&arenas[i], space, __ATOMIC_RELEASE);
    return space;
}
void vy_give_back(void) {
    for (unsigned i = 0; i < 16; i++) {
        void *space = __atomic_load_n(&arenas[i], __ATOMIC_ACQUIRE);
        if (space) mspace_trim(space, 0);
    }
}
#elif defined(Q36_NO_GPU)
uint64_t vy_free_memory(uint64_t *largest) {
    if (largest) *largest = 0;
    return 0;
}
#endif /* on a computer the graphics card says it: q36_vulkan.c */
#ifndef __PROSPERO__
void vy_give_back(void) {
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}
#endif

/* The driver's folder for compiled kernels has one of two names. */
bool vy_cache_file(char *to, size_t room, const char *name) {
    static const char *const kind[] = {"mesa_shader_cache_db", "mesa_shader_cache"};
    const char *folder = getenv("MESA_SHADER_CACHE_DIR");
    for (unsigned i = 0; folder && *folder && i < 2; i++) {
        if (snprintf(to, room, "%s/%s", folder, kind[i]) >= (int)room || access(to, F_OK)) continue;
        return snprintf(to, room, "%s/%s/%s", folder, kind[i], name) < (int)room;
    }
    return false;
}

/* The note says for which build it is: another one may need less. */
unsigned vy_memory_was_short(void) {
    char name[512], build[32] = "";
    unsigned mib = 0;
    FILE *f = vy_cache_file(name, sizeof name, "veyra-short") ? fopen(name, "r") : NULL;
    if (!f) return 0;
    if (fscanf(f, "%31[^\n]\n%u", build, &mib) != 2 || strcmp(build, __DATE__ " " __TIME__) || mib > VY_SHORT_MOST) mib = 0;
    fclose(f);
    return mib;
}

static bool short_now;
bool vy_memory_is_short(void) { return __atomic_load_n(&short_now, __ATOMIC_RELAXED); }
bool vy_memory_short_now(void) { return __atomic_exchange_n(&short_now, false, __ATOMIC_RELAXED); }

void vy_memory_short(void) { __atomic_store_n(&short_now, true, __ATOMIC_RELAXED); }

void vy_memory_short_note(void) {
    char name[512];
    const unsigned mib = vy_memory_was_short() + VY_SHORT_STEP;
    if (mib > VY_SHORT_MOST) return;
    FILE *f = vy_cache_file(name, sizeof name, "veyra-short") ? fopen(name, "w") : NULL;
    if (!f) return;
    fprintf(f, "%s\n%u\n", __DATE__ " " __TIME__, mib);
    fclose(f);
}

bool vy_route_tracing(void) {
    pthread_once(&trace_once, trace_open);
    return trace_file != NULL;
}
void vy_route_trace(unsigned layer, const uint32_t *ids, unsigned n) {
    if (!vy_route_tracing()) return;
    fputc((int)layer, trace_file);
    for (unsigned i = 0; i < n; i++) fputc((int)ids[i], trace_file);
    if (layer == 0) fflush(trace_file);
}

uint64_t vy_barriers;

static struct { int token[4096], count, from, draft, wrong; } oracle;

void vy_oracle_set(const int *token, int count, int from, int draft, int wrong) {
    oracle.count = count < 4096 ? count : 4096;
    if (oracle.count > 0) memcpy(oracle.token, token, (size_t)oracle.count * sizeof *token);
    oracle.from = from, oracle.draft = draft, oracle.wrong = wrong;
}

int vy_oracle_draft(int pos, int *tokens, int room) {
    const int at = pos - oracle.from, left = oracle.count - at;
    int n = oracle.draft < room ? oracle.draft : room;
    if (n > left) n = left;
    if (oracle.count < 1 || at < 0 || n < 2 || oracle.token[at] != tokens[0]) return 0;
    for (int i = 1; i < n; i++) tokens[i] = oracle.token[at + i];
    if (oracle.wrong > 0 && oracle.wrong < n) tokens[oracle.wrong] ^= 1;
    return n;
}
