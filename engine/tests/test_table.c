/* Checks vy_table.c: rows of a table in one file or in pieces are the file's.
 *
 *   test_table PATH ROW_BYTES [ORIGINAL]   ORIGINAL is the file PATH's pieces came from
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vy_table.h"

#define CHECK(ok) do { if (!(ok)) { printf("FAIL line %d: %s\n", __LINE__, #ok); return 1; } } while (0)

static uint64_t state = 88172645463325252ull;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: test_table PATH ROW_BYTES [ORIGINAL]\n"); return 2; }
    const uint32_t row = (uint32_t)atoi(argv[2]);
    int fd = open(argv[argc > 3 ? 3 : 1], O_RDONLY);
    struct stat st;
    CHECK(fd >= 0 && !fstat(fd, &st) && row);
    uint64_t size;
    int first = vy_pieces_open(argv[1], &size);
    CHECK(first >= 0 && size == (uint64_t)st.st_size);
    close(first);
    struct vy_table *t = vy_table_open(argv[1]);
    CHECK(t);
    enum { MOST = 4096 };
    uint64_t *at = malloc(MOST * sizeof *at);
    uint8_t *got = malloc((size_t)MOST * row + 16), *want = malloc(row);
    CHECK(at && got && want);
    for (int round = 0; round < 60; round++) {
        uint32_t n = round % 3 ? 16 : 1 + (uint32_t)(next() % MOST);
        for (uint32_t i = 0; i < n; i++) {
            at[i] = next() % ((size - row) / row + 1) * row + (round % 2 ? 0 : next() % 2);
            if (at[i] > size - row) at[i] = size - row;
            if (i % 5 == 4) at[i] = at[next() % i];             /* a repeat */
            if (i % 7 == 6) at[i] = at[i - 1] + row <= size - row ? at[i - 1] + row : at[i - 1]; /* a neighbour */
            if (i % 11 == 10) { uint64_t edge = (512ull << 20) * (1 + next() % (size / (512ull << 20) + 1)); at[i] = edge - row / 2 <= size - row ? edge - row / 2 : size - row; }
        }
        memset(got + (size_t)n * row, 0xa5, 16);
        CHECK(vy_table_read(t, at, n, row, got));
        for (int k = 0; k < 16; k++) CHECK(got[(size_t)n * row + k] == 0xa5);
        for (uint32_t i = 0; i < n; i++) {
            CHECK(pread(fd, want, row, (off_t)at[i]) == (ssize_t)row);
            CHECK(!memcmp(want, got + (size_t)i * row, row));
        }
    }
    at[0] = size - row + 1;
    CHECK(!vy_table_read(t, at, 1, row, got)); /* past the end */
    struct vy_table_stats s = vy_table_stats(t);
    printf("ok: %llu rows, %llu from the cache, %llu reads, %.2f s\n", (unsigned long long)s.rows, (unsigned long long)s.cached, (unsigned long long)s.reads, s.seconds);
    vy_table_close(t);
    return 0;
}
