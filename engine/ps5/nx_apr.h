/* Reads files into GPU memory with the PS5's storage DMA (AMPR's APR reads).
 *
 * read() cannot write to memory the GPU has mapped, and staging costs a copy of
 * the whole model. The DMA writes to any direct memory mapped with its rights:
 * nx_apr_window() maps the memory behind a GPU buffer a second time with them.
 *
 * The calls and their arguments are as PS5LM's llama.cpp patches use them
 * (patches/0041-ps5-apr-prefetch.patch, GPL-3.0).
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef NX_APR_H
#define NX_APR_H

#include <stdbool.h>
#include <stdint.h>

enum { NX_APR_FILE_ALIGN = 4096 };

/* Finds a file for the DMA; false if it cannot read it or its size differs. */
bool nx_apr_open(const char *path, uint64_t size, uint32_t *file);

/* The address at which the DMA can write p's memory; NULL if bytes from p on
 * are not direct memory, or not in one mapping. Windows stay until close. */
void *nx_apr_window(void *p, uint64_t bytes);

/* Reads into an address from nx_apr_window(). offset and bytes are multiples of
 * NX_APR_FILE_ALIGN. Waits until the data is there. */
bool nx_apr_read(uint32_t file, void *window, uint64_t bytes, uint64_t offset);

/* Reads are cut into pieces of chunk bytes (at most 4 MiB), batch of them to a
 * submission, and depth submissions run at once. 0 keeps a value. */
void nx_apr_tune(uint32_t chunk, uint32_t batch, uint32_t depth);

/* The last failure's code and the call it came from. */
const char *nx_apr_error(void);

void nx_apr_close(void);

#endif
