/* Files that are written, some of them many GiB.
 *
 * The PS5 holds back what a title writes: measured, the first 1.3 GB go at 240 MB/s, then it gets 25, 8 and at last
 * 2 MB/s until it is started again, whatever the calls. Other programs on the console are not held back. So Veyra has a
 * small one of its own (ps5/tools/writer.c), which takes the bytes over a connection within the console and writes them.
 * vy_files_helper() names the function that starts it. Without one, and if it goes away, the same calls write directly.
 *
 * Any thread may write, but not once a file is being closed.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_FILES_H
#define VY_FILES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct vy_file;

/* Opens a file for writing, and makes it if it is not there; fresh empties it. NULL with errno if that fails. */
struct vy_file *vy_file_open(const char *path, bool fresh);
bool vy_file_write(struct vy_file *, const void *data, size_t bytes, uint64_t at); /* false with errno */
bool vy_file_size(struct vy_file *, uint64_t bytes);
bool vy_file_sync(struct vy_file *); /* everything is on the drive when this returns */
bool vy_file_close(struct vy_file *);

/* start returns a connected socket to a helper, or -1. It is called when a file is opened and no helper is there, at most
 * once a minute, and never by two threads at once. NULL: no helper. */
void vy_files_helper(int (*start)(void));
bool vy_files_helped(void); /* a helper is there */

/* What goes over the connection: a request, its bytes after it, and an answer to each. The same machine on both sides. */
enum { VY_FILES_MAGIC = 0x31574656, VY_FILES_OPEN = 1, VY_FILES_WRITE, VY_FILES_SIZE, VY_FILES_SYNC, VY_FILES_CLOSE };
enum { VY_FILES_FRESH = 1, VY_FILES_MOST = 8 << 20 }; /* bytes with one request at most */
struct vy_files_request {
    uint32_t magic, what;
    int32_t file;   /* what the answer to VY_FILES_OPEN said */
    uint32_t bytes; /* that follow: of the file, or of its path */
    uint64_t at;    /* place, size, or VY_FILES_FRESH */
};
struct vy_files_answer {
    int32_t value; /* 0 or the file, -1 if it failed */
    int32_t error; /* errno */
};

#endif
