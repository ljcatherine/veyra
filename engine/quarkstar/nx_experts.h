/* Experts that do not all fit in memory.
 *
 * nx_experts_pack() copies a GGUF's experts, once, on a PC, into pieces of at
 * most 512 MiB: gate, up and down of an expert together, in the layout the GPU
 * kernels read. The console answers random reads of such pieces in parallel,
 * which it does not for one large file (docs/ENGINE.md). The table of token
 * embeddings is there too, for the same reason.
 *
 * At run time each layer has a number of slots in GPU memory. The GPU asks for
 * the experts it chose, nx_experts_need() gives their slots, and reads those
 * that are missing over the ones used least. In a large batch almost every
 * expert is used, so the missing ones pass through a spare buffer instead.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef NX_EXPERTS_H
#define NX_EXPERTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { NX_EXPERTS = 256, NX_EXPERT_LAYERS = 64, NX_EXPERT_PIECE = 512 << 20, NX_EXPERT_ALIGN = 4096 };

struct nx_expert_layer {
    uint32_t type[3], bytes[3]; /* of the gate, up and down parts */
    uint32_t record, pad;       /* bytes from one expert to the next */
    uint64_t offset;            /* of the first record */
    uint16_t order[NX_EXPERTS]; /* the expert in each place, most used first */
    float use[NX_EXPERTS];      /* how often a token uses each expert, by calibration */
};

struct nx_expert_header { /* the start of the first piece */
    char magic[8]; /* "NXEXPRT1" */
    uint32_t header_bytes, layers;
    uint64_t model_bytes; /* the size of the GGUF this was made from */
    uint64_t embedding;   /* where the token embeddings start, and their rows */
    uint32_t embedding_type, embedding_row, embedding_rows, pad;
    struct nx_expert_layer layer[NX_EXPERT_LAYERS];
};

/* Makes the folder from a GGUF. counts is a text file with one line of 256
 * numbers a layer, or NULL. Returns 0, or prints what is wrong. */
int nx_experts_pack(const char *model, const char *counts, const char *folder);

/* Bytes of a block of 256 weights, 0 for types the paged kernels do not read. */
uint32_t nx_expert_block(uint32_t type);

struct nx_experts;
struct nx_experts *nx_experts_open(const char *folder, uint64_t model_bytes);
void nx_experts_close(struct nx_experts *);
const struct nx_expert_header *nx_experts_header(const struct nx_experts *);

/* Shares budget bytes out among the first layers layers, so that the uses
 * expected to miss are fewest, and at most spare bytes of one layer miss.
 * Returns the bytes the slots take: more than budget if that is too small. */
uint64_t nx_experts_plan(struct nx_experts *, uint32_t layers, uint64_t budget, uint64_t spare);
uint32_t nx_experts_slots(const struct nx_experts *, uint32_t layer);

/* The memory of a layer's slots, and the two spare buffers. */
void nx_experts_place(struct nx_experts *, uint32_t layer, uint8_t *memory);
void nx_experts_spare(struct nx_experts *, uint8_t *a, uint8_t *b, uint64_t bytes);

/* Fills every slot with the most used experts. */
bool nx_experts_load(struct nx_experts *);

/* The slots of count experts a few tokens chose, with every one of them there. */
bool nx_experts_need(struct nx_experts *, uint32_t layer, const uint16_t *ids, uint32_t count, uint16_t *slots);

/* The slot of every expert a batch used, uses[e] times each. Slots from
 * nx_experts_slots() on are in spare buffer layer % 2. Afterwards, call
 * nx_experts_after() to read ahead for the next layer. */
bool nx_experts_batch(struct nx_experts *, uint32_t layer, uint32_t tokens, const uint32_t uses[NX_EXPERTS], uint16_t slots[NX_EXPERTS]);
bool nx_experts_after(struct nx_experts *, uint32_t layer, uint32_t layers, uint32_t tokens);

/* Rows of the token embeddings. */
bool nx_experts_embedding(struct nx_experts *, const int *tokens, uint32_t count, uint8_t *out);

struct nx_expert_stats { uint64_t asked, missed, bytes, stalls, ahead, moved; double seconds, worst; };
struct nx_expert_stats nx_experts_stats(struct nx_experts *, bool reset);

#endif
