/* Random reads of rows from tables of many gigabytes, such as Qwen4's n-grams.
 *
 * On the PS5 every read from a new place in a large file first looks up where
 * that place is on the drive: 0.7 ms, one lookup at a time for each file. From
 * one file of 10 GiB that allows 1,400 rows a second, whatever the threads. The
 * same table in files of up to 512 MiB, each with its own lookups that stay in
 * memory, gives 24,000 rows a second to 16 threads and 57,000 to 64. So a table
 * may be a folder of pieces: PATH/part-000, PATH/part-001, ..., all of one size
 * except the last. A plain file works too.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef NX_TABLE_H
#define NX_TABLE_H

#include <stdbool.h>
#include <stdint.h>

/* Opens PATH, or the first piece of the folder PATH; *size is that of the whole. */
int nx_pieces_open(const char *path, uint64_t *size);

struct nx_table;
struct nx_table *nx_table_open(const char *path);
void nx_table_close(struct nx_table *t);

/* Copies count rows of bytes each, starting at offsets of the file, to out one
 * after the other. Any order and repeats are fine. */
bool nx_table_read(struct nx_table *t, const uint64_t *offsets, uint32_t count, uint32_t bytes, uint8_t *out);

/* What nx_table_read has done so far. */
struct nx_table_stats { uint64_t rows, cached, reads; double seconds; };
struct nx_table_stats nx_table_stats(const struct nx_table *t);
struct nx_table_stats nx_table_last(void); /* of the table opened last */

#endif
