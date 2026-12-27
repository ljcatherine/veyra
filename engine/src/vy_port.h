/* What the engine needs from the console, in place of a file mapping.
 *
 * The engine keeps a model as one address range and names every weight by its
 * address in it. On the PS5 a mapped GGUF exhausts the system's memory and
 * freezes the shell, so the range is only reserved: vy_model_need() gives the
 * parts the CPU reads (header, norms, embeddings) memory and loads them, and
 * vy_model_copy() reads the rest from the file straight to its place. The same
 * code runs on Linux, where the engine is checked against the reference.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_PORT_H
#define VY_PORT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Whether models are reserved instead of mapped: on the PS5, or with VEYRA_RESERVE=1. */
bool vy_model_reserved_mode(void);

/* The size of a GGUF's metadata and tensor list, 0 if the file is not one. */
uint64_t vy_gguf_header_bytes(int fd);

/* Reserves size bytes of address space for the file; NULL if it cannot. */
const uint8_t *vy_model_reserve(int fd, uint64_t size);
void vy_model_release(const uint8_t *base);

/* While on, a model opened on this thread gets addresses for its header only:
 * enough for a table that is read from the file, whatever its size. */
void vy_model_header_only(bool on);

/* Loads [p, p + bytes) of a reserved model in place. Repeats cost nothing. */
bool vy_model_need(const void *p, uint64_t bytes);

/* Copies one row of a table too large to keep, such as Muse's 2.5 GiB of
 * embeddings: from memory if the row is there, else from the file. The last
 * rows used stay in a small cache. */
bool vy_model_row(void *dst, const void *src, uint64_t bytes);

/* Whether p is in a reserved model, so its bytes may be only in the file. */
bool vy_model_owns(const void *p);

/* Copies from a reserved model, or from ordinary memory. Large copies read
 * with several threads through a staging buffer each: the kernel cannot read a
 * file into memory the GPU has mapped (EFAULT). */
bool vy_model_copy(void *dst, const void *src, uint64_t bytes);

/* Bytes read and seconds spent in vy_model_copy and vy_model_need so far. */
void vy_model_io_stats(uint64_t *bytes, double *seconds);

/* Bytes the GPU can still get in all, 0 if the system does not say, and in one
 * piece (largest may be NULL). */
uint64_t vy_free_memory(uint64_t *largest);
/* Gives freed heap memory back to the system. On the console the GPU's memory comes from the same pool. */
void vy_give_back(void);

/* A file of our own in the driver's folder for compiled kernels, so that both are deleted together. False if there is no
 * such folder. */
bool vy_cache_file(char *to, size_t room, const char *name);

/* The GPU's memory ran out beside the experts. A step that failed for it gives them VY_SHORT_STEP MiB less, and notes it
 * for the following starts of this build. */
enum { VY_SHORT_STEP = 128, VY_SHORT_MOST = 1024 };
void vy_memory_short(void);        /* an allocation failed */
bool vy_memory_is_short(void);
bool vy_memory_short_now(void);    /* the same, and forgets it */
void vy_memory_short_note(void);
unsigned vy_memory_was_short(void); /* what the note says, in MiB */

/* Barriers recorded for the GPU so far. */
extern uint64_t vy_barriers;

/* Drafts that are known to be right, to time how much a longer draft costs:
 * tokens of an earlier run from place `from` on. `wrong` spoils the token at
 * that place of each draft, 0 none. No tokens turns it off. */
void vy_oracle_set(const int *token, int count, int from, int draft, int wrong);
/* Fills tokens[1..] after tokens[0] at place pos. Returns the draft's length, at least 2, or 0. */
int vy_oracle_draft(int pos, int *tokens, int room);

/* With VEYRA_ROUTE_TRACE=FILE, appends which experts each token used: one byte
 * for the layer, then one per expert. The tokens of a batch follow in order. */
bool vy_route_tracing(void);
void vy_route_trace(unsigned layer, const uint32_t *ids, unsigned n);

/* A title must not call exit(): the engine's fatal errors come here. */
_Noreturn void vy_exit(int code);

/* What posix_memalign gave. */
#ifdef _WIN32
#define vy_free_aligned _aligned_free
#else
#define vy_free_aligned free
#endif

static inline void vy_cpu_relax(void) { __builtin_ia32_pause(); }

/* The engine's sources get these names; a reserved model is not theirs to drop. */
int vy_madvise(void *p, size_t bytes, int advice);
int vy_munmap(void *p, size_t bytes);
int vy_mprotect(void *p, size_t bytes, int protection);
#ifdef VY_ENGINE
#include <stdlib.h>
#include <sys/mman.h>
#define madvise vy_madvise
#define munmap vy_munmap
#define mprotect vy_mprotect
#ifdef __PROSPERO__
#include <fcntl.h>
#include <unistd.h>
/* The console has no posix_fadvise: these are hints, nothing depends on them. */
#define posix_fadvise(fd, offset, bytes, advice) ((void)(fd), (void)(offset), (void)(bytes), 0)
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
#endif
#define exit vy_exit
/* The SDK names these, the console leaves them at address 0 (the lab's job "imports" lists such functions). */
#define isatty(fd) ((void)(fd), 0)
#define mkstemp vy_mkstemp
int vy_mkstemp(char *path);
#endif
#endif

#endif
