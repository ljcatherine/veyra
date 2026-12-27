/* A payload that writes files for Veyra: the PS5 holds back what a title writes, but not this (engine/src/vy_files.h).
 *
 * The app sends it to the ELF loader itself (ps5/app/writer.cpp), with a port and a secret in the place of the mark below.
 * It connects back to that port within the console, says the secret, does what it is asked, and ends with the connection.
 * It listens nowhere, and writes only below /data and /mnt.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../../engine/src/vy_files.h"

#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

/* "VEYRA-WRITER:" and then, as the app puts it there, the port in two bytes and the secret in 16. */
__attribute__((used)) static volatile unsigned char mark[48] = "VEYRA-WRITER:";
enum { MARK = 13, SECRET = 16, FILES = 64 };

static bool all_in(int s, void *data, size_t bytes) {
    for (char *p = data; bytes;) {
        const ssize_t n = recv(s, p, bytes, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n, bytes -= (size_t)n;
    }
    return true;
}
static bool all_out(int s, const void *data, size_t bytes) {
    for (const char *p = data; bytes;) {
        const ssize_t n = send(s, p, bytes, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n, bytes -= (size_t)n;
    }
    return true;
}

#ifndef ROOTS
#define ROOTS "/data/", "/mnt/"
#endif
static bool allowed(const char *path) {
    static const char *const roots[] = {ROOTS};
    for (size_t i = 0; i < sizeof roots / sizeof *roots; i++) if (!strncmp(path, roots[i], strlen(roots[i]))) return !strstr(path, "/../");
    return false;
}

static bool write_all(int fd, const char *p, size_t bytes, off_t at) {
    while (bytes) {
        errno = 0;
        const ssize_t n = pwrite(fd, p, bytes, at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (!errno) errno = ENOSPC;
            return false;
        }
        p += n, bytes -= (size_t)n, at += n;
    }
    return true;
}

int main(void) {
    unsigned char hello[SECRET];
    struct sockaddr_in to = {.sin_family = AF_INET};
#ifdef __FreeBSD__
    to.sin_len = sizeof to;
#endif
    memcpy(&to.sin_port, (const void *)(mark + MARK), 2); /* in the order of the network */
    memcpy(hello, (const void *)(mark + MARK + 2), SECRET);
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    signal(SIGPIPE, SIG_IGN);
    umask(0); /* the app is another user, and deletes these files */
#ifdef SYS_thr_set_name
    syscall(SYS_thr_set_name, -1, "veyra-writer.elf");
#endif
    char *buffer = malloc(VY_FILES_MOST);
    const int s = socket(AF_INET, SOCK_STREAM, 0);
    if (!to.sin_port || !buffer || s < 0 || connect(s, (struct sockaddr *)&to, sizeof to) || !all_out(s, hello, sizeof hello)) return 1;
    int file[FILES];
    for (int i = 0; i < FILES; i++) file[i] = -1;
    for (struct vy_files_request r; all_in(s, &r, sizeof r);) {
        if (r.magic != VY_FILES_MAGIC || r.bytes > VY_FILES_MOST || !all_in(s, buffer, r.bytes)) break;
        struct vy_files_answer a = {0};
        bool ok = false;
        errno = EBADF;
        if (r.what == VY_FILES_OPEN) {
            int i = 0;
            while (i < FILES && file[i] >= 0) i++;
            if (i == FILES) errno = EMFILE;
            else if (!r.bytes || buffer[r.bytes - 1] || !allowed(buffer)) errno = EACCES;
            else file[i] = open(buffer, O_RDWR | O_CREAT | (r.at & VY_FILES_FRESH ? O_TRUNC : 0), 0666), ok = file[i] >= 0, a.value = i;
        } else if (r.file >= 0 && r.file < FILES && file[r.file] >= 0) {
            const int fd = file[r.file];
            if (r.what == VY_FILES_WRITE) ok = write_all(fd, buffer, r.bytes, (off_t)r.at);
            else if (r.what == VY_FILES_SIZE) ok = !ftruncate(fd, (off_t)r.at);
            else if (r.what == VY_FILES_SYNC) ok = !fsync(fd);
            else if (r.what == VY_FILES_CLOSE) ok = !close(fd), file[r.file] = -1;
            else errno = EINVAL;
        }
        if (!ok) a.value = -1, a.error = errno;
        if (!all_out(s, &a, sizeof a)) break;
    }
    return 0; /* its files are closed with it */
}
