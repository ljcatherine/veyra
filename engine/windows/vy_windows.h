/* What the engine's sources expect of a POSIX system, on Windows.
 *
 * The Makefile puts this file in front of every source of the Windows build, and
 * engine/windows/include answers the headers Windows does not have. Only what the
 * engine uses is here.
 *
 * Files opened for reading are opened for overlapped reads, so that threads read
 * one file side by side as they do with pread on Linux. Use pread on them, not read.
 * Sockets are ints with SOCKET_BIT set, so that close() knows them from files.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_WINDOWS_H
#define VY_WINDOWS_H

#include <direct.h>
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* -------------------------------------------------------------- files */
#define O_DIRECT 0x10000000 /* past the file cache */
#define O_NONBLOCK 0x20000000
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#define F_GETFL 3
#define F_SETFL 4
#define F_SETFD 2
#define F_DUPFD_CLOEXEC 0x406
#define FD_CLOEXEC 1

int vy_open(const char *path, int flags, ...);
int vy_close(int fd);
ssize_t vy_pread(int fd, void *to, size_t bytes, int64_t offset);
ssize_t vy_pwrite(int fd, const void *from, size_t bytes, int64_t offset);
int vy_fcntl(int fd, int what, ...);
int vy_rename(const char *from, const char *to); /* replaces what is there */
int vy_isatty(int fd);                           /* a console, not NUL */
bool vy_random(void *to, size_t bytes);

#define open vy_open
#define close(fd) vy_close(fd)
#define pread(fd, to, bytes, offset) vy_pread(fd, to, bytes, offset)
#define pwrite(fd, from, bytes, offset) vy_pwrite(fd, from, bytes, offset)
#define fcntl vy_fcntl
#define rename(from, to) vy_rename(from, to)
#define mkdir(path, mode) _mkdir(path)
#undef isatty
#define isatty(fd) vy_isatty(fd)
#define realpath(path, to) _fullpath(to, path, _MAX_PATH)
#define fsync(fd) _commit(fd)

/* Hints about the file cache. */
#define posix_fadvise(fd, offset, bytes, advice) ((void)(fd), (void)(offset), (void)(bytes), 0)
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4

/* ------------------------------------------------------------- memory */
/* Give it back with vy_free_aligned (vy_port.h). */
#define posix_memalign(to, align, bytes) ((*(to) = _aligned_malloc(bytes, align)) ? 0 : ENOMEM)

/* ------------------------------------------------------- the computer */
#define _SC_PAGESIZE 1
#define _SC_NPROCESSORS_ONLN 2
long vy_sysconf(int what);
#define sysconf vy_sysconf
#define getpagesize() 4096
#define setenv(name, value, replace) _putenv_s(name, value)
#define unsetenv(name) _putenv_s(name, "")

/* -------------------------------------------------- time and signals */
/* Sleep() waits for the next tick, up to 16 ms. */
void vy_sleep_us(uint64_t us);
#define usleep(us) vy_sleep_us(us)
#define localtime_r(at, to) (localtime_s(to, at) ? NULL : (to))

#define SIGPIPE 13 /* does not exist: a closed connection is an error of send */
#define SA_RESTART 0
struct sigaction { void (*sa_handler)(int); int sa_flags; int sa_mask; };
int vy_sigaction(int sig, const struct sigaction *to, struct sigaction *before);
#define sigaction(sig, to, before) vy_sigaction(sig, to, before)
#undef sigemptyset
#define sigemptyset(set) (*(set) = 0)
#define signal(sig, handler) ((void)(sig), (void)(handler))

/* The library ignores a given stack, the system makes one of that size. */
#define pthread_attr_setstack(attr, at, bytes) ((void)(at), pthread_attr_setstacksize(attr, bytes))

#endif
