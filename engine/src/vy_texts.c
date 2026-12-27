/* See vy_texts.h.
 *
 * A file is a page with a header, then its body in blocks of 4 MiB, filled up to a whole page: it is read past the
 * system's cache, by several threads. The body of a .rows file is the rows of one piece, array after array. That of a
 * .mark file is the names of its pieces, the tokens, what the caller wants back, the rows after the last piece, and the
 * state.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vy_texts.h"

#include <dirent.h>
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

#include "vy_files.h"
#include "vy_port.h"
#include "vy_sha256.h"

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

enum { PAGE = 4096, BLOCK = 4 << 20, SUMS = 480, THREADS = 4, ROWS = 1, MARK = 2, PATHS = 1100 };

struct head {
    char magic[8]; /* "VYTEXT1" */
    uint32_t kind, count;
    uint64_t key, body; /* bytes after this page, without the filling */
    uint8_t name[16];
    uint32_t pieces, more_bytes, pad;
    uint64_t bytes, state;
    uint8_t text[32];
    uint64_t names_sum, tokens_sum, more_sum;
    uint64_t used;       /* this and the next may change later, so they count as 0 in sum */
    uint32_t shared, pad2;
    uint64_t sum; /* of this page */
    uint64_t block[SUMS];
};
_Static_assert(sizeof(struct head) <= PAGE, "the header is one page");

struct piece { uint8_t name[16]; uint64_t key, size; uint32_t marks; bool held; };

struct vy_texts {
    char folder[1024];
    uint64_t most, total;
    struct vy_text_shape shape;
    struct piece *piece;
    struct vy_mark **mark;
    uint32_t pieces, piece_room, marks, mark_room;
};

/* ------------------------------------------------------------- sums */

static inline uint64_t turned(uint64_t x, int n) { return x << n | x >> (64 - n); }

/* Finds damage, not intent. Four lanes, so that it is much faster than the drive. */
static uint64_t sum_of(const void *data, size_t bytes) {
    const uint64_t a = 0x9e3779b185ebca87ull, b = 0xc2b2ae3d27d4eb4full;
    uint64_t lane[4] = {a, b, a ^ b, bytes}, w[4];
    const uint8_t *p = data;
    for (; bytes >= sizeof w; p += sizeof w, bytes -= sizeof w) {
        memcpy(w, p, sizeof w);
        for (int i = 0; i < 4; i++) lane[i] = turned(lane[i] + w[i] * b, 31) * a;
    }
    memset(w, 0, sizeof w);
    if (bytes) memcpy(w, p, bytes);
    uint64_t sum = 0;
    for (int i = 0; i < 4; i++) sum = turned(sum ^ turned(lane[i] + w[i] * b, 31) * a, 27) * b;
    return sum ^ sum >> 32;
}

static uint64_t head_sum(const struct head *h) {
    struct head copy = *h;
    copy.used = copy.sum = copy.shared = 0;
    return sum_of(&copy, sizeof copy);
}

/* ------------------------------------------------------------- names */

static void hex(char *to, const uint8_t *from, int bytes) {
    for (int i = 0; i < bytes; i++) sprintf(to + 2 * i, "%02x", from[i]);
}

static void path_of(const struct vy_texts *t, char *to, uint64_t key, const uint8_t name[16], int kind) {
    char text[33];
    hex(text, name, 16);
    snprintf(to, PATHS, "%s/%016llx-%s.%s", t->folder, (unsigned long long)key, text, kind == ROWS ? "rows" : "mark");
}

/* KEY-NAME.rows or .mark. Returns which of them, or 0. */
static int name_read(const char *file, uint64_t *key, uint8_t name[16]) {
    if (strlen(file) != 16 + 1 + 32 + 5 || file[16] != '-') return 0;
    uint8_t bytes[24];
    for (int i = 0; i < 48; i++) {
        const char c = file[i < 16 ? i : i + 1];
        const int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (v < 0) return 0;
        bytes[i / 2] = (uint8_t)(i % 2 ? bytes[i / 2] | v : v << 4);
    }
    *key = 0;
    for (int i = 0; i < 8; i++) *key = *key << 8 | bytes[i];
    memcpy(name, bytes + 8, 16);
    return !strcmp(file + 49, ".rows") ? ROWS : !strcmp(file + 49, ".mark") ? MARK : 0;
}

static uint32_t whole_pieces(uint32_t count) { return count ? (count - 1) / VY_TEXT_PIECE : 0; }

static int by_count(const void *a, const void *b) {
    const uint32_t x = (*(struct vy_mark *const *)a)->count, y = (*(struct vy_mark *const *)b)->count;
    return (x > y) - (x < y);
}

/* The names of a text's whole pieces, and of a mark at its end. before gets the marks it goes through, shortest first. */
struct chain { uint8_t (*piece)[16], end[16]; uint32_t pieces, befores; struct vy_mark **before; };

static void chain_free(struct chain *c) { free(c->piece), free(c->before); }

static bool chain_of(const struct vy_texts *t, const int *tokens, uint32_t count, struct chain *c) {
    *c = (struct chain){.pieces = whole_pieces(count)};
    c->piece = malloc((c->pieces + 1) * sizeof *c->piece);
    c->before = malloc((t->marks + 1) * sizeof *c->before);
    if (!c->piece || !c->before) return chain_free(c), false;
    uint32_t shorter = 0;
    for (uint32_t i = 0; i < t->marks; i++) if (t->mark[i]->ours && t->mark[i]->count < count) c->before[shorter++] = t->mark[i];
    qsort(c->before, shorter, sizeof *c->before, by_count);
    struct vy_sha256 s;
    uint8_t all[32];
    vy_sha256_init(&s);
    uint32_t at = 0, piece = 0, next = 0;
    while (at < count) {
        uint32_t stop = count;
        if (piece < c->pieces && (piece + 1) * VY_TEXT_PIECE < stop) stop = (piece + 1) * VY_TEXT_PIECE;
        if (next < shorter && c->before[next]->count < stop) stop = c->before[next]->count;
        for (uint32_t i = at; i < stop; i++) {
            const int32_t token = tokens[i];
            vy_sha256_add(&s, &token, sizeof token);
        }
        at = stop;
        vy_sha256_end(s, all);
        if (piece < c->pieces && at == (piece + 1) * VY_TEXT_PIECE) memcpy(c->piece[piece++], all, 16);
        for (; next < shorter && c->before[next]->count == at; next++)
            if (!memcmp(c->before[next]->name, all, 16)) c->before[c->befores++] = c->before[next];
    }
    memcpy(c->end, all, 16);
    return true;
}

/* ------------------------------------------------------------- what is there */

static struct piece *piece_find(const struct vy_texts *t, uint64_t key, const uint8_t name[16]) {
    for (uint32_t i = 0; i < t->pieces; i++) if (t->piece[i].key == key && !memcmp(t->piece[i].name, name, 16)) return &t->piece[i];
    return NULL;
}

static struct piece *piece_add(struct vy_texts *t, uint64_t key, const uint8_t name[16], uint64_t size) {
    if (t->pieces == t->piece_room) {
        struct piece *more = realloc(t->piece, (t->piece_room + 64) * sizeof *more);
        if (!more) return NULL;
        t->piece = more, t->piece_room += 64;
    }
    struct piece *p = &t->piece[t->pieces++];
    *p = (struct piece){.key = key, .size = size};
    memcpy(p->name, name, 16);
    t->total += size;
    return p;
}

static void piece_drop(struct vy_texts *t, struct piece *p) {
    char path[PATHS];
    path_of(t, path, p->key, p->name, ROWS);
    unlink(path);
    t->total -= p->size;
    *p = t->piece[--t->pieces];
}

static bool mark_add(struct vy_texts *t, struct vy_mark *m) {
    if (t->marks == t->mark_room) {
        struct vy_mark **more = realloc(t->mark, (t->mark_room + 64) * sizeof *more);
        if (!more) return false;
        t->mark = more, t->mark_room += 64;
    }
    t->mark[t->marks++] = m;
    t->total += m->size;
    for (uint32_t i = 0; i < m->pieces; i++) {
        struct piece *p = piece_find(t, m->key, m->piece[i]);
        if (p) p->marks++;
    }
    return true;
}

static void mark_free(struct vy_mark *m) {
    if (m) free(m->piece);
    free(m);
}

/* The pieces that no other mark needs go with it. */
static void mark_drop(struct vy_texts *t, struct vy_mark *m) {
    char path[PATHS];
    uint32_t i = 0;
    while (i < t->marks && t->mark[i] != m) i++;
    if (i == t->marks) return;
    path_of(t, path, m->key, m->name, MARK);
    unlink(path);
    t->mark[i] = t->mark[--t->marks];
    t->total -= m->size;
    for (i = 0; i < m->pieces; i++) {
        struct piece *p = piece_find(t, m->key, m->piece[i]);
        if (p && !--p->marks && !p->held) piece_drop(t, p);
    }
    mark_free(m);
}

/* A piece that cannot be used takes the marks with it that need it. */
static void piece_damaged(struct vy_texts *t, uint64_t key, const uint8_t name[16]) {
    uint8_t bad[16];
    memcpy(bad, name, 16);
    for (uint32_t i = t->marks; i-- > 0;) {
        struct vy_mark *m = t->mark[i];
        bool uses = false;
        for (uint32_t j = 0; m->key == key && j < m->pieces && !uses; j++) uses = !memcmp(m->piece[j], bad, 16);
        if (uses) mark_drop(t, m); /* the one that takes its place was looked at before */
    }
    struct piece *p = piece_find(t, key, bad);
    if (p) piece_drop(t, p);
}

static void orphans_drop(struct vy_texts *t) {
    for (uint32_t i = t->pieces; i-- > 0;) if (!t->piece[i].marks && !t->piece[i].held) piece_drop(t, &t->piece[i]);
}

static bool room_for(struct vy_texts *t, uint64_t bytes) {
    if (t->total + bytes > t->most) orphans_drop(t);
    while (t->total + bytes > t->most) {
        struct vy_mark *oldest = NULL;
        for (uint32_t i = 0; i < t->marks; i++) if (!oldest || t->mark[i]->used < oldest->used) oldest = t->mark[i];
        if (!oldest) return false;
        mark_drop(t, oldest);
    }
    return true;
}

static uint64_t in_pages(uint64_t bytes) { return (bytes + PAGE - 1) / PAGE * PAGE; }

static bool head_good(const struct head *h, int kind, uint64_t key, const uint8_t name[16], uint64_t size) {
    return !memcmp(h->magic, "VYTEXT1", 8) && h->kind == (uint32_t)kind && h->key == key && !memcmp(h->name, name, 16) && h->sum == head_sum(h) &&
           h->body <= (uint64_t)SUMS * BLOCK && size == PAGE + in_pages(h->body);
}

static bool read_all(int fd, void *data, size_t bytes, uint64_t at) {
    for (char *p = data; bytes;) {
        const ssize_t n = pread(fd, p, bytes, (off_t)at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n, bytes -= (size_t)n, at += (uint64_t)n;
    }
    return true;
}

static struct vy_mark *mark_read(const struct vy_texts *t, const char *path, uint64_t key, const uint8_t name[16]) {
    struct stat st;
    struct head h;
    struct vy_mark *m = calloc(1, sizeof *m);
    const int fd = open(path, O_RDONLY);
    bool ok = m && fd >= 0 && !fstat(fd, &st) && read_all(fd, &h, sizeof h, 0) && head_good(&h, MARK, key, name, (uint64_t)st.st_size) &&
              h.count && h.pieces == whole_pieces(h.count);
    const size_t names = ok ? h.pieces * sizeof *m->piece : 0;
    ok = ok && (m->piece = malloc(names + 1)) && read_all(fd, m->piece, names, PAGE) && h.names_sum == sum_of(m->piece, names);
    if (fd >= 0) close(fd);
    if (!ok) return mark_free(m), NULL;
    m->count = h.count, m->pieces = h.pieces, m->more_bytes = h.more_bytes, m->more_sum = h.more_sum, m->shared = h.shared != 0;
    m->ours = key == t->shape.key, m->key = key, m->bytes = h.bytes, m->state = h.state, m->used = h.used, m->size = (uint64_t)st.st_size;
    memcpy(m->name, name, 16), memcpy(m->text, h.text, 32);
    return m;
}

static bool folder_make(const char *folder) {
    char part[1024];
    struct stat st;
    const size_t length = strlen(folder);
    if (!length || length >= sizeof part) return false;
    for (size_t i = 1; i <= length; i++) if (folder[i] == '/' || !folder[i]) {
        memcpy(part, folder, i);
        part[i] = 0;
        if (mkdir(part, 0777) && (stat(part, &st) || !S_ISDIR(st.st_mode))) return false;
    }
    return true;
}

static bool ends_in_tmp(const char *file) {
    const size_t n = strlen(file);
    return n > 4 && !strcmp(file + n - 4, ".tmp");
}

struct vy_texts *vy_texts_open(const char *folder, uint64_t most, const struct vy_text_shape *shape) {
    if (!folder || strlen(folder) >= sizeof((struct vy_texts *)0)->folder || !shape || shape->arrays > VY_TEXT_ARRAYS) return NULL;
    for (uint32_t i = 0; i < shape->arrays; i++)
        if (!shape->array[i].bytes || !shape->array[i].tokens || VY_TEXT_PIECE % shape->array[i].tokens) return NULL;
    struct vy_texts *t = calloc(1, sizeof *t);
    DIR *d = NULL;
    if (!t || !folder_make(folder) || !(d = opendir(folder))) return free(t), NULL;
    strcpy(t->folder, folder);
    t->most = most, t->shape = *shape;
    char path[PATHS];
    for (const struct dirent *e; (e = readdir(d));) {
        uint64_t key;
        uint8_t name[16];
        struct stat st;
        snprintf(path, sizeof path, "%s/%.60s", folder, e->d_name);
        /* Only names of ours: whatever else is in the folder stays. */
        char start[64];
        snprintf(start, sizeof start, "%.54s", e->d_name);
        const int kind = name_read(start, &key, name);
        if (kind && ends_in_tmp(e->d_name)) unlink(path);
        else if (strlen(e->d_name) != 54) continue;
        else if (kind == ROWS && !stat(path, &st)) piece_add(t, key, name, (uint64_t)st.st_size);
        else if (kind == MARK) {
            struct vy_mark *m = mark_read(t, path, key, name);
            if (!m) unlink(path);
            else if (!mark_add(t, m)) mark_free(m);
        }
    }
    closedir(d);
    /* The order of a folder is no order, so the pieces are counted now. */
    for (uint32_t i = 0; i < t->pieces; i++) t->piece[i].marks = 0;
    for (uint32_t i = t->marks; i-- > 0;) {
        struct vy_mark *m = t->mark[i];
        uint32_t there = 0;
        while (there < m->pieces && piece_find(t, m->key, m->piece[there])) there++;
        for (uint32_t j = 0; j < there; j++) piece_find(t, m->key, m->piece[j])->marks++;
        if (there == m->pieces) continue;
        m->pieces = there;
        mark_drop(t, m);
    }
    orphans_drop(t);
    room_for(t, 0);
    return t;
}

void vy_texts_close(struct vy_texts *t) {
    if (!t) return;
    for (uint32_t i = 0; i < t->marks; i++) mark_free(t->mark[i]);
    free(t->mark), free(t->piece), free(t);
}

void vy_texts_forget(struct vy_texts *t) {
    while (t && t->marks) mark_drop(t, t->mark[t->marks - 1]);
    if (t) orphans_drop(t);
}

void vy_texts_clear(const char *folder) {
    DIR *d = opendir(folder);
    char path[PATHS], start[64];
    uint64_t key;
    uint8_t name[16];
    for (const struct dirent *e; d && (e = readdir(d));) {
        snprintf(start, sizeof start, "%.54s", e->d_name);
        if (!name_read(start, &key, name) || (e->d_name[54] && strcmp(e->d_name + 54, ".tmp"))) continue;
        snprintf(path, sizeof path, "%s/%.60s", folder, e->d_name);
        unlink(path);
    }
    if (d) closedir(d);
}

uint64_t vy_texts_bytes(const struct vy_texts *t) { return t ? t->total : 0; }

/* ------------------------------------------------------------- bodies */

struct part { uint64_t at, bytes, from; uint8_t *own; uint32_t array; }; /* own: not the model's. array: STATE, or one of the rows */
struct body { struct part part[VY_TEXT_ARRAYS + 4]; uint32_t parts; uint64_t bytes; };
enum { STATE = VY_TEXT_ARRAYS };

static void body_add(struct body *b, uint32_t array, void *own, uint64_t from, uint64_t bytes) {
    if (!bytes) return;
    b->part[b->parts++] = (struct part){b->bytes, bytes, from, own, array};
    b->bytes += bytes;
}

static void body_rows(struct body *b, const struct vy_text_shape *s, uint32_t from, uint32_t to) {
    for (uint32_t i = 0; i < s->arrays; i++) {
        const uint64_t first = from / s->array[i].tokens * (uint64_t)s->array[i].bytes;
        body_add(b, i, NULL, first, to / s->array[i].tokens * (uint64_t)s->array[i].bytes - first);
    }
}

static struct body piece_body(const struct vy_text_shape *s, uint32_t piece) {
    struct body b = {.parts = 0};
    body_rows(&b, s, piece * VY_TEXT_PIECE, (piece + 1) * VY_TEXT_PIECE);
    return b;
}

static struct body mark_body(const struct vy_text_shape *s, uint32_t count, void *names, void *tokens, void *more, uint32_t more_bytes, uint64_t state) {
    struct body b = {.parts = 0};
    const uint32_t pieces = whole_pieces(count);
    body_add(&b, 0, names, 0, pieces * 16ull);
    body_add(&b, 0, tokens, 0, count * 4ull);
    body_add(&b, 0, more, 0, more_bytes);
    body_rows(&b, s, pieces * VY_TEXT_PIECE, count);
    body_add(&b, STATE, NULL, 0, state);
    return b;
}

static bool body_copy(const struct body *b, const struct vy_text_memory *m, uint64_t at, uint8_t *data, uint64_t bytes, bool load) {
    for (uint32_t i = 0; bytes && i < b->parts; i++) {
        const struct part *p = &b->part[i];
        if (at >= p->at + p->bytes) continue;
        const uint64_t in = at - p->at, some = bytes < p->bytes - in ? bytes : p->bytes - in;
        if (p->own) {
            if (!load) memcpy(data, p->own + in, some); /* loading them is up to vy_texts_tokens() and _more() */
        } else if (!(p->array == STATE ? m->state(m->of, p->from + in, data, some, load) : m->rows(m->of, p->array, p->from + in, data, some, load))) return false;
        at += some, data += some, bytes -= some;
    }
    return !bytes;
}

static uint32_t blocks_of(uint64_t body) { return (uint32_t)((body + BLOCK - 1) / BLOCK); }
static uint64_t block_bytes(uint64_t body, uint32_t block) {
    const uint64_t left = body - (uint64_t)block * BLOCK;
    return left < BLOCK ? left : BLOCK;
}

/* ------------------------------------------------------------- saving */

static enum vy_text_result file_write(struct vy_texts *t, struct head *h, const struct body *b, const struct vy_text_memory *m, uint8_t *buffer,
                                      vy_text_stop stop, void *of) {
    char path[PATHS], made[PATHS + 4];
    path_of(t, path, h->key, h->name, (int)h->kind);
    snprintf(made, sizeof made, "%s.tmp", path);
    if (b->bytes > (uint64_t)SUMS * BLOCK) return VY_TEXT_FAILED;
    struct vy_file *f = vy_file_open(made, true);
    if (!f) {
        fprintf(stderr, "veyra: cannot write %s: %s\n", made, strerror(errno));
        return VY_TEXT_FAILED;
    }
    memcpy(h->magic, "VYTEXT1", 8);
    h->body = b->bytes;
    enum vy_text_result result = VY_TEXT_SAVED;
    for (uint32_t i = 0; result == VY_TEXT_SAVED && i < blocks_of(b->bytes); i++) {
        const uint64_t bytes = block_bytes(b->bytes, i), whole = in_pages(bytes);
        if (stop && stop(of)) { result = VY_TEXT_STOPPED; break; }
        if (!body_copy(b, m, (uint64_t)i * BLOCK, buffer, bytes, false)) { result = VY_TEXT_FAILED; break; }
        memset(buffer + bytes, 0, whole - bytes);
        h->block[i] = sum_of(buffer, bytes);
        if (!vy_file_write(f, buffer, whole, PAGE + (uint64_t)i * BLOCK)) result = VY_TEXT_FAILED;
    }
    const int error = errno;
    if (result == VY_TEXT_SAVED) {
        h->sum = head_sum(h);
        memset(buffer, 0, PAGE);
        memcpy(buffer, h, sizeof *h);
        if (!vy_file_write(f, buffer, PAGE, 0)) result = VY_TEXT_FAILED;
    }
    if (!vy_file_close(f) && result == VY_TEXT_SAVED) result = VY_TEXT_FAILED;
    if (result == VY_TEXT_SAVED && rename(made, path)) result = VY_TEXT_FAILED;
    if (result == VY_TEXT_FAILED) fprintf(stderr, "veyra: a text was not saved: %s\n", strerror(errno ? errno : error));
    if (result != VY_TEXT_SAVED) unlink(made);
    return result;
}

static struct vy_mark *mark_named(const struct vy_texts *t, const uint8_t name[16]) {
    for (uint32_t i = 0; i < t->marks; i++) if (t->mark[i]->ours && !memcmp(t->mark[i]->name, name, 16)) return t->mark[i];
    return NULL;
}

static void mark_used(const struct vy_texts *t, struct vy_mark *m) {
    char path[PATHS];
    m->used = (uint64_t)time(NULL);
    path_of(t, path, m->key, m->name, MARK);
    const int fd = open(path, O_RDWR);
    if (fd < 0) return;
    const uint32_t shared = m->shared;
    if (pwrite(fd, &m->used, sizeof m->used, offsetof(struct head, used)) < 0 || pwrite(fd, &shared, sizeof shared, offsetof(struct head, shared)) < 0)
        fprintf(stderr, "veyra: %s: %s\n", path, strerror(errno)); /* it only seems older than it is */
    close(fd);
}

/* The two newest marks of a text stay, and older ones at distances that double: a text can be taken up again near any
 * place, and even a long one has few. */
static void marks_thin(struct vy_texts *t, const struct chain *c, uint32_t count) {
    uint64_t last = 0;
    uint32_t kept = 0;
    for (uint32_t i = c->befores; i-- > 0;) {
        struct vy_mark *m = c->before[i];
        const uint64_t behind = count - m->count;
        if (m->shared || kept < 1 || behind >= 2 * last) {
            if (!m->shared) kept++, last = behind;
        } else mark_drop(t, m);
    }
}

static uint64_t size_of(const struct body *b) { return PAGE + in_pages(b->bytes); }

static uint64_t text_size(const struct vy_texts *t, const struct vy_text *x, const struct chain *c, bool only_rows, bool missing) {
    const struct body piece = piece_body(&t->shape, 0), end = mark_body(&t->shape, x->count, "", "", "", x->more_bytes, x->state);
    uint64_t bytes = only_rows || (missing && mark_named(t, c->end)) ? 0 : size_of(&end);
    for (uint32_t i = 0; i < c->pieces; i++) if (!missing || !piece_find(t, t->shape.key, c->piece[i])) bytes += size_of(&piece);
    return bytes;
}

uint64_t vy_texts_missing(struct vy_texts *t, const struct vy_text *x, bool only_rows) {
    struct chain c;
    if (!t || !x->count || !chain_of(t, x->tokens, x->count, &c)) return 0;
    const uint64_t bytes = text_size(t, x, &c, only_rows, true);
    chain_free(&c);
    return bytes;
}

static void hold(struct vy_texts *t, const struct chain *c, bool on) {
    for (uint32_t i = 0; i < c->pieces; i++) {
        struct piece *p = piece_find(t, t->shape.key, c->piece[i]);
        if (p) p->held = on;
    }
}

static enum vy_text_result mark_write(struct vy_texts *t, const struct vy_text *x, const struct vy_text_memory *m, const struct chain *c, uint8_t *buffer,
                                      vy_text_stop stop, void *of) {
    struct vy_mark *k = calloc(1, sizeof *k);
    const size_t names = c->pieces * sizeof *c->piece;
    if (!k || !(k->piece = malloc(names + 1))) return mark_free(k), VY_TEXT_FAILED;
    memcpy(k->piece, c->piece, names);
    struct head h = {.kind = MARK, .count = x->count, .key = t->shape.key, .pieces = c->pieces, .more_bytes = x->more_bytes, .shared = x->shared,
                     .bytes = x->bytes, .state = x->state, .used = (uint64_t)time(NULL)};
    memcpy(h.name, c->end, 16);
    struct vy_sha256 s;
    vy_sha256_init(&s);
    vy_sha256_add(&s, x->written, x->bytes);
    vy_sha256_end(s, h.text);
    h.names_sum = sum_of(c->piece, names), h.tokens_sum = sum_of(x->tokens, x->count * 4ull), h.more_sum = sum_of(x->more, x->more_bytes);
    const struct body b = mark_body(&t->shape, x->count, c->piece, (void *)x->tokens, (void *)x->more, x->more_bytes, x->state);
    const enum vy_text_result result = room_for(t, size_of(&b)) ? file_write(t, &h, &b, m, buffer, stop, of) : VY_TEXT_FAILED;
    if (result != VY_TEXT_SAVED) return mark_free(k), result;
    k->count = x->count, k->pieces = c->pieces, k->more_bytes = x->more_bytes, k->more_sum = h.more_sum, k->shared = x->shared, k->ours = true;
    k->key = t->shape.key, k->bytes = x->bytes, k->state = x->state, k->used = h.used, k->size = size_of(&b);
    memcpy(k->name, h.name, 16), memcpy(k->text, h.text, 32);
    if (!mark_add(t, k)) return mark_free(k), VY_TEXT_FAILED;
    return VY_TEXT_SAVED;
}

enum vy_text_result vy_texts_save(struct vy_texts *t, const struct vy_text *x, const struct vy_text_memory *m, bool only_rows, vy_text_stop stop, void *of) {
    struct chain c;
    if (!t || !x->count || !chain_of(t, x->tokens, x->count, &c)) return VY_TEXT_FAILED;
    void *buffer = NULL;
    enum vy_text_result result = VY_TEXT_SAVED;
    if (text_size(t, x, &c, only_rows, false) > t->most || posix_memalign(&buffer, 1 << 14, BLOCK)) {
        chain_free(&c);
        return VY_TEXT_FAILED;
    }
    hold(t, &c, true);
    for (uint32_t i = 0; result == VY_TEXT_SAVED && i < c.pieces; i++) {
        if (piece_find(t, t->shape.key, c.piece[i])) continue;
        const struct body b = piece_body(&t->shape, i);
        struct head h = {.kind = ROWS, .count = (i + 1) * VY_TEXT_PIECE, .key = t->shape.key};
        memcpy(h.name, c.piece[i], 16);
        result = room_for(t, size_of(&b)) ? file_write(t, &h, &b, m, buffer, stop, of) : VY_TEXT_FAILED;
        struct piece *p = result == VY_TEXT_SAVED ? piece_add(t, t->shape.key, c.piece[i], size_of(&b)) : NULL;
        if (p) p->held = true;
        else if (result == VY_TEXT_SAVED) result = VY_TEXT_FAILED;
    }
    struct vy_mark *there = mark_named(t, c.end);
    if (result == VY_TEXT_SAVED && !only_rows) {
        if (there) {
            there->shared |= x->shared;
            mark_used(t, there);
        } else {
            /* Room for it may take marks of the same text, so what it goes through is looked up again. */
            result = mark_write(t, x, m, &c, buffer, stop, of);
            struct chain now;
            if (result == VY_TEXT_SAVED && chain_of(t, x->tokens, x->count, &now)) marks_thin(t, &now, x->count), chain_free(&now);
        }
    }
    hold(t, &c, false);
    vy_free_aligned(buffer);
    chain_free(&c);
    return result;
}

/* ------------------------------------------------------------- finding */

static int by_bytes(const void *a, const void *b) {
    const uint64_t x = (*(struct vy_mark *const *)a)->bytes, y = (*(struct vy_mark *const *)b)->bytes;
    return (x > y) - (x < y);
}

struct vy_mark *vy_texts_find(struct vy_texts *t, const char *written, size_t bytes, uint32_t more_than) {
    if (!t || !t->marks) return NULL;
    struct vy_mark **try = malloc(t->marks * sizeof *try), *best = NULL;
    uint32_t count = 0;
    if (!try) return NULL;
    for (uint32_t i = 0; i < t->marks; i++)
        if (t->mark[i]->ours && t->mark[i]->count > more_than && t->mark[i]->bytes <= bytes) try[count++] = t->mark[i];
    qsort(try, count, sizeof *try, by_bytes);
    struct vy_sha256 s;
    uint8_t text[32];
    vy_sha256_init(&s);
    for (uint32_t i = 0; i < count; i++) {
        vy_sha256_add(&s, written + s.bytes, try[i]->bytes - s.bytes);
        vy_sha256_end(s, text);
        if (!memcmp(text, try[i]->text, 32) && (!best || try[i]->count > best->count)) best = try[i];
    }
    free(try);
    return best;
}

/* A part of a mark's body that is the caller's. */
static void *own_read(struct vy_texts *t, struct vy_mark *m, uint64_t from, size_t bytes, uint64_t want, bool tokens) {
    char path[PATHS];
    struct head h;
    path_of(t, path, m->key, m->name, MARK);
    const int fd = open(path, O_RDONLY);
    void *data = fd >= 0 ? malloc(bytes + 1) : NULL;
    bool ok = data && read_all(fd, data, bytes, PAGE + from);
    if (ok && tokens) ok = read_all(fd, &h, sizeof h, 0), want = h.tokens_sum;
    if (fd >= 0) close(fd);
    if (ok && sum_of(data, bytes) == want) return data;
    free(data);
    fprintf(stderr, "veyra: a saved text was damaged and is gone\n");
    mark_drop(t, m);
    return NULL;
}

int *vy_texts_tokens(struct vy_texts *t, struct vy_mark *m) { return own_read(t, m, m->pieces * 16ull, m->count * 4ull, 0, true); }
void *vy_texts_more(struct vy_texts *t, struct vy_mark *m) { return own_read(t, m, m->pieces * 16ull + m->count * 4ull, m->more_bytes, m->more_sum, false); }

static int by_use(const void *a, const void *b) {
    const uint64_t x = (*(struct vy_mark *const *)a)->used, y = (*(struct vy_mark *const *)b)->used;
    return (x < y) - (x > y);
}

void vy_texts_each(struct vy_texts *t, bool (*each)(void *of, struct vy_mark *), void *of) {
    if (!t) return;
    if (t->marks) qsort(t->mark, t->marks, sizeof *t->mark, by_use);
    for (uint32_t i = 0; i < t->marks && each(of, t->mark[i]); i++);
}

uint32_t vy_texts_common(struct vy_texts *t, const int *tokens, uint32_t count) {
    struct chain c;
    if (!t || !t->marks || count <= VY_TEXT_PIECE || !chain_of(t, tokens, count, &c)) return 0;
    qsort(t->mark, t->marks, sizeof *t->mark, by_use);
    uint32_t most = 0, common = 0, looked = 0;
    int *there = malloc((VY_TEXT_PIECE + 1) * sizeof *there);
    for (int pass = 0; there && pass < 2; pass++) for (uint32_t i = 0; i < t->marks && looked < 8; i++) {
        const struct vy_mark *m = t->mark[i];
        uint32_t same = 0;
        while (m->ours && same < m->pieces && same < c.pieces && !memcmp(m->piece[same], c.piece[same], 16)) same++;
        if (!pass) { if (same > most) most = same; continue; }
        if (!most) break;
        if (!m->ours || same != most) continue;
        /* Where they part is in the piece after the last common one. */
        const uint32_t from = same * VY_TEXT_PIECE, less = m->count < count ? m->count : count;
        const uint32_t some = less - from < VY_TEXT_PIECE + 1 ? less - from : VY_TEXT_PIECE + 1;
        char path[PATHS];
        path_of(t, path, m->key, m->name, MARK);
        const int fd = open(path, O_RDONLY);
        looked++;
        uint32_t n = 0;
        if (fd >= 0 && read_all(fd, there, some * 4ull, PAGE + m->pieces * 16ull + from * 4ull)) while (n < some && there[n] == tokens[from + n]) n++;
        if (fd >= 0) close(fd);
        if (from + n > common) common = from + n;
    }
    free(there);
    chain_free(&c);
    return common;
}

/* ------------------------------------------------------------- loading */

struct file { uint8_t name[16]; int kind; struct head *head; struct body body; atomic_bool bad; };
struct loading {
    const struct vy_texts *t;
    const struct vy_text_memory *memory;
    struct file *file;
    struct { uint32_t file, block; } *job;
    uint32_t files, jobs;
    atomic_uint next;
    atomic_bool failed;
};

static void *load_thread(void *arg) {
    struct loading *l = arg;
    void *buffer = NULL;
    int fd = -1;
    uint32_t open_file = UINT32_MAX;
    if (posix_memalign(&buffer, 1 << 14, BLOCK)) {
        l->failed = true;
        return NULL;
    }
    for (uint32_t i; !l->failed && (i = atomic_fetch_add(&l->next, 1)) < l->jobs;) {
        struct file *f = &l->file[l->job[i].file];
        const uint32_t block = l->job[i].block;
        if (open_file != l->job[i].file) {
            char path[PATHS];
            path_of(l->t, path, f->head->key, f->name, f->kind);
            if (fd >= 0) close(fd);
            fd = open(path, O_RDONLY | O_DIRECT);
            if (fd < 0) fd = open(path, O_RDONLY);
            open_file = l->job[i].file;
        }
        const uint64_t bytes = block_bytes(f->body.bytes, block);
        if (fd < 0 || !read_all(fd, buffer, in_pages(bytes), PAGE + (uint64_t)block * BLOCK) || sum_of(buffer, bytes) != f->head->block[block]) f->bad = l->failed = true;
        else if (!body_copy(&f->body, l->memory, (uint64_t)block * BLOCK, buffer, bytes, true)) l->failed = true;
    }
    if (fd >= 0) close(fd);
    vy_free_aligned(buffer);
    return NULL;
}

bool vy_texts_load(struct vy_texts *t, struct vy_mark *m, const struct vy_text_memory *memory, uint32_t have) {
    const uint32_t skip = have / VY_TEXT_PIECE < m->pieces ? have / VY_TEXT_PIECE : m->pieces;
    struct loading l = {.t = t, .memory = memory, .files = m->pieces - skip + 1};
    l.file = calloc(l.files, sizeof *l.file);
    struct head *heads = l.file ? malloc(l.files * sizeof *heads) : NULL;
    bool ok = heads != NULL;
    for (uint32_t i = 0; ok && i < l.files; i++) {
        struct file *f = &l.file[i];
        char path[PATHS];
        struct stat st;
        const bool end = i + 1 == l.files;
        f->kind = end ? MARK : ROWS, f->head = &heads[i];
        memcpy(f->name, end ? m->name : m->piece[skip + i], 16);
        f->body = end ? mark_body(&t->shape, m->count, "", "", "", m->more_bytes, m->state) : piece_body(&t->shape, skip + i);
        path_of(t, path, m->key, f->name, f->kind);
        const int fd = open(path, O_RDONLY);
        const bool good = fd >= 0 && !fstat(fd, &st) && read_all(fd, f->head, sizeof *f->head, 0) && head_good(f->head, f->kind, m->key, f->name, (uint64_t)st.st_size) &&
                          f->head->body == f->body.bytes;
        if (fd >= 0) close(fd);
        if (!good) ok = false, f->bad = true;
        l.jobs += blocks_of(f->body.bytes);
    }
    l.job = ok ? malloc((l.jobs + 1) * sizeof *l.job) : NULL;
    ok = ok && l.job;
    if (ok) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < l.files; i++) for (uint32_t b = 0; b < blocks_of(l.file[i].body.bytes); b++) l.job[n].file = i, l.job[n++].block = b;
        pthread_t thread[THREADS - 1];
        int started = 0;
        while (started < THREADS - 1 && !pthread_create(&thread[started], NULL, load_thread, &l)) started++;
        load_thread(&l);
        while (started) pthread_join(thread[--started], NULL);
        ok = !l.failed;
    }
    bool damaged = false;
    for (uint32_t i = 0; l.file && i < l.files; i++) damaged |= l.file[i].bad;
    if (ok) mark_used(t, m);
    else if (damaged) {
        fprintf(stderr, "veyra: a saved text was damaged and is gone\n");
        const uint64_t key = m->key;
        if (l.file[l.files - 1].bad) mark_drop(t, m);
        for (uint32_t i = 0; i + 1 < l.files; i++) if (l.file[i].bad) piece_damaged(t, key, l.file[i].name);
    }
    free(l.job), free(heads), free(l.file);
    return ok;
}
