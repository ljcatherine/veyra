/* Checks vy_port.c on Linux: that a reserved model gives the file's bytes.
 *
 *   VEYRA_RESERVE=1 test_port FILE.gguf
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vy_port.h"

#define CHECK(ok) do { if (!(ok)) { printf("FAIL line %d: %s\n", __LINE__, #ok); return 1; } } while (0)

static uint64_t state = 88172645463325252ull;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }

static bool same_as_file(int fd, const uint8_t *p, uint64_t bytes, uint64_t offset) {
    uint8_t *want = malloc(bytes);
    bool ok = want && pread(fd, want, bytes, (off_t)offset) == (ssize_t)bytes && !memcmp(p, want, bytes);
    free(want);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) { printf("usage: test_port FILE.gguf\n"); return 2; }
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    CHECK(fd >= 0 && !fstat(fd, &st));
    CHECK(vy_model_reserved_mode());
    const uint64_t size = (uint64_t)st.st_size, header = vy_gguf_header_bytes(fd);
    CHECK(header > 24 && header < size);
    CHECK(size > 64u << 20); /* the longest range below */
    const uint8_t *m = vy_model_reserve(fd, size);
    CHECK(m && vy_model_owns(m) && vy_model_owns(m + size - 1) && !vy_model_owns(&state));

    CHECK(vy_model_need(m, header) && same_as_file(fd, m, header, 0));
    CHECK(vy_model_need(m + size - 1, 1) && same_as_file(fd, m + size - 1, 1, size - 1)); /* a last page that is not full */
    for (int i = 0; i < 400; i++) {
        uint64_t bytes = 1 + next() % (i % 10 ? 70000 : 3000000), at = next() % (size - bytes);
        CHECK(vy_model_need(m + at, bytes) && same_as_file(fd, m + at, bytes, at));
    }
    uint64_t before, after;
    double seconds;
    vy_model_io_stats(&before, &seconds);
    CHECK(vy_model_need(m, header)); /* loaded already: no reads */
    vy_model_io_stats(&after, &seconds);
    CHECK(before == after);

    uint8_t *dst = malloc((64u << 20) + 64);
    CHECK(dst);
    for (int i = 0; i < 60; i++) {
        uint64_t bytes = 1 + next() % (i % 6 ? 5000000 : 64u << 20), at = next() % (size - bytes), shift = next() % 32;
        memset(dst + shift + bytes, 0xa5, 16);
        CHECK(vy_model_copy(dst + shift, m + at, bytes) && same_as_file(fd, dst + shift, bytes, at));
        for (int k = 0; k < 16; k++) CHECK(dst[shift + bytes + k] == 0xa5);
    }
    const uint64_t row = 13312, rows = size / row; /* one row of Muse's embeddings */
    for (int i = 0; i < 3000; i++) {
        uint64_t at = next() % (i % 2 ? 50 : rows) * row;
        CHECK(vy_model_row(dst, m + at, row) && same_as_file(fd, dst, row, at));
    }
    vy_model_io_stats(&before, &seconds);
    CHECK(vy_model_row(dst, m + 7 * row, row) && vy_model_row(dst, m + 7 * row, row));
    vy_model_io_stats(&after, &seconds);
    CHECK(after - before <= row);
    CHECK(vy_model_copy(dst, m + size - 100, 100) && same_as_file(fd, dst, 100, size - 100));
    CHECK(vy_model_copy(dst, "ordinary", 8) && !memcmp(dst, "ordinary", 8));
    vy_model_release(m);
    CHECK(!vy_model_owns(m));
    printf("ok: header of %llu bytes, 400 ranges in place, 60 copies, 3000 rows\n", (unsigned long long)header);
    return 0;
}
