/* See vy_files.h.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vy_files.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifndef _WIN32
#include <sys/socket.h>
#endif

#ifndef O_BINARY
#define O_BINARY 0
#endif

struct vy_file {
    atomic_int fd;  /* -1 while the helper has the file */
    int remote;     /* its number there */
    uint32_t life;  /* of the helper that has it */
    char path[];
};

static struct {
    pthread_mutex_t mu;
    int (*start)(void);
    int socket;
    uint32_t life;
    int64_t tried; /* seconds, when one was started last; 0: never */
} helper = {.mu = PTHREAD_MUTEX_INITIALIZER, .socket = -1, .life = 1};

#ifndef _WIN32
static bool all_out(int s, const void *data, size_t bytes) {
    for (const char *p = data; bytes;) {
        const ssize_t n = send(s, p, bytes, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n, bytes -= (size_t)n;
    }
    return true;
}
static bool all_in(int s, void *data, size_t bytes) {
    for (char *p = data; bytes;) {
        const ssize_t n = recv(s, p, bytes, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n, bytes -= (size_t)n;
    }
    return true;
}
/* With the lock. False if the helper has gone; else the answer is its own. */
static bool ask(uint32_t what, int file, uint64_t at, const void *data, uint32_t bytes, struct vy_files_answer *a) {
    const struct vy_files_request r = {VY_FILES_MAGIC, what, file, bytes, at};
    if (helper.socket < 0) return false;
    if (all_out(helper.socket, &r, sizeof r) && all_out(helper.socket, data, bytes) && all_in(helper.socket, a, sizeof *a)) return true;
    close(helper.socket);
    helper.socket = -1, helper.life++;
    return false;
}
#else
static bool ask(uint32_t what, int file, uint64_t at, const void *data, uint32_t bytes, struct vy_files_answer *a) {
    return (void)what, (void)file, (void)at, (void)data, (void)bytes, (void)a, false;
}
#endif

void vy_files_helper(int (*start)(void)) {
    pthread_mutex_lock(&helper.mu);
    helper.start = start, helper.tried = 0;
#ifndef _WIN32
    if (!start && helper.socket >= 0) close(helper.socket), helper.socket = -1, helper.life++;
#endif
    pthread_mutex_unlock(&helper.mu);
}

bool vy_files_helped(void) {
    pthread_mutex_lock(&helper.mu);
    const bool there = helper.socket >= 0;
    pthread_mutex_unlock(&helper.mu);
    return there;
}

/* Hands a request to the helper that has the file. False if it is gone: then the file is open here instead, or not, with
 * errno. What the helper wrote before is in the file all the same. */
static bool helped(struct vy_file *f, uint32_t what, uint64_t at, const void *data, uint32_t bytes, bool *ok) {
    if (f->fd >= 0) return false;
    struct vy_files_answer a = {0};
    pthread_mutex_lock(&helper.mu);
    const bool done = f->fd < 0 && f->life == helper.life && ask(what, f->remote, at, data, bytes, &a);
    if (!done && f->fd < 0) f->fd = open(f->path, O_RDWR | O_CREAT | O_BINARY, 0666);
    pthread_mutex_unlock(&helper.mu);
    if (!done) return false;
    *ok = a.value >= 0;
    if (!*ok) errno = a.error;
    return true;
}

struct vy_file *vy_file_open(const char *path, bool fresh) {
    const size_t length = strlen(path) + 1;
    struct vy_file *f = malloc(sizeof *f + length);
    if (!f) return NULL;
    memcpy(f->path, path, length);
    f->fd = -1;
    struct vy_files_answer a = {.value = -1};
    pthread_mutex_lock(&helper.mu);
    const int64_t now = (int64_t)time(NULL);
    if (helper.socket < 0 && helper.start && (!helper.tried || now - helper.tried >= 60 || now < helper.tried)) helper.tried = now, helper.socket = helper.start();
    const bool done = ask(VY_FILES_OPEN, 0, fresh ? VY_FILES_FRESH : 0, path, (uint32_t)length, &a);
    f->life = helper.life, f->remote = a.value;
    pthread_mutex_unlock(&helper.mu);
    if (done && a.value >= 0) return f;
    /* Also if the helper may not open it. */
    f->fd = open(path, O_RDWR | O_CREAT | O_BINARY | (fresh ? O_TRUNC : 0), 0666);
    if (f->fd >= 0) return f;
    const int error = errno;
    free(f);
    errno = error;
    return NULL;
}

bool vy_file_write(struct vy_file *f, const void *data, size_t bytes, uint64_t at) {
    const char *p = data;
    while (bytes) {
        const uint32_t some = bytes < VY_FILES_MOST ? (uint32_t)bytes : VY_FILES_MOST;
        bool ok;
        if (helped(f, VY_FILES_WRITE, at, p, some, &ok)) {
            if (!ok) return false;
            p += some, at += some, bytes -= some;
            continue;
        }
        if (f->fd < 0) return false;
        errno = 0;
        const ssize_t n = pwrite(f->fd, p, bytes < 1u << 30 ? bytes : 1u << 30, (off_t)at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (!errno) errno = ENOSPC;
            return false;
        }
        p += n, at += (uint64_t)n, bytes -= (size_t)n;
    }
    return true;
}

bool vy_file_size(struct vy_file *f, uint64_t bytes) {
    bool ok;
    return helped(f, VY_FILES_SIZE, bytes, NULL, 0, &ok) ? ok : f->fd >= 0 && !ftruncate(f->fd, (off_t)bytes);
}

bool vy_file_sync(struct vy_file *f) {
    bool ok;
    return helped(f, VY_FILES_SYNC, 0, NULL, 0, &ok) ? ok : f->fd >= 0 && !fsync(f->fd);
}

bool vy_file_close(struct vy_file *f) {
    if (!f) return true;
    bool ok = true;
    if (f->fd < 0 && !helped(f, VY_FILES_CLOSE, 0, NULL, 0, &ok)) ok = f->fd >= 0;
    if (f->fd >= 0 && close(f->fd)) ok = false;
    const int error = errno;
    free(f);
    errno = error;
    return ok;
}
