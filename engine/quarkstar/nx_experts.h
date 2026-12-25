/* Experts that do not all fit in memory.
 *
 * nx_experts_pack() copies a GGUF's experts, once, on a PC, into pieces of at
 * most 512 MiB: gate, up and down of an expert together, in the layout the GPU
 * kernels read. The console answers random reads of such pieces in parallel,
 * which it does not for one large file (docs/ENGINE.md). The table of token
 * embeddings is there too, for the same reason. model.gguf in the same folder
 * is the rest of the model, so the console does not need the original file.
 *
 * At run time layers with records of one size share slots in GPU memory. The
 * GPU asks for the experts it chose, nx_experts_need() gives their slots, and
 * reads those that are missing over the ones used least. In a large batch
 * almost every expert is used, so the missing ones pass through a spare buffer
 * instead. Memory that only batches need can be lent to experts in between.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef NX_EXPERTS_H
#define NX_EXPERTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum { NX_EXPERTS = 256, NX_EXPERT_LAYERS = 64, NX_EXPERT_PIECE = 512 << 20, NX_EXPERT_ALIGN = 4096 };
#define NX_EXPERT_GROUP (3ull << 30) /* a buffer of slots is smaller. With lent memory behind it, it must stay below 4 GiB */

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
    uint32_t embedding_type, embedding_row, embedding_rows;
    uint32_t rest;        /* pages of 4096 bytes in model.gguf: the GGUF without its experts */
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

/* A layer that only ever runs for one token at a time, as a draft layer does,
 * gets so many slots and needs no spare room. Call it before the next two. */
void nx_experts_alone(struct nx_experts *, uint32_t layer, uint32_t slots);

/* Shares budget bytes out among the first layers layers, so that the uses
 * expected to miss are fewest, and at most spare bytes of one layer miss.
 * Returns the bytes the slots take: more than budget if that is too small. */
uint64_t nx_experts_plan(struct nx_experts *, uint32_t layers, uint64_t budget, uint64_t spare);

/* A plan puts every layer in a group with a buffer of its own. Slots of a group
 * are numbered through all its layers: so many for good, and those bytes. */
uint32_t nx_experts_group(const struct nx_experts *, uint32_t layer);
uint32_t nx_experts_slots(const struct nx_experts *, uint32_t layer);
uint64_t nx_experts_bytes(const struct nx_experts *, uint32_t group); /* 0 for a group there is not */

/* The same for slots and both spare buffers together: finds the spare size
 * that lets the fewest uses miss. Returns it, or 0 if budget is too small. */
uint64_t nx_experts_fit(struct nx_experts *, uint32_t layers, uint64_t budget);

/* The memory of a group's slots, and the two spare buffers. What a group has
 * beyond nx_experts_bytes() are slots only while it is lent, apart from a part
 * that is kept. The spare buffers may be there. */
bool nx_experts_place(struct nx_experts *, uint32_t group, uint8_t *memory, uint64_t bytes);
void nx_experts_keep(struct nx_experts *, uint32_t group, uint64_t from, uint64_t bytes);
void nx_experts_spare(struct nx_experts *, uint8_t *a, uint8_t *b, uint64_t bytes);

/* Lends the memory of batches to experts, or takes it back: before the first
 * step of up to 15 tokens, and before anything of a batch is written. The GPU
 * must be idle, and the pager must have answered everything. */
bool nx_experts_lend(struct nx_experts *, bool on);

/* Waits until nothing writes to that memory any more, so that it can go. */
void nx_experts_quiet(struct nx_experts *);

/* Fills every slot with the most used experts. */
bool nx_experts_load(struct nx_experts *);

/* The slots of count experts a few tokens chose, with every one of them there. */
bool nx_experts_need(struct nx_experts *, uint32_t layer, const uint16_t *ids, uint32_t count, uint16_t *slots);

/* The slot of every expert a batch used, uses[e] times each. Slots from
 * nx_experts_slots() on are in spare buffer layer % 2, not in lent memory. Then call
 * nx_experts_after() to read ahead for the next layer. */
bool nx_experts_batch(struct nx_experts *, uint32_t layer, uint32_t tokens, const uint32_t uses[NX_EXPERTS], uint16_t slots[NX_EXPERTS]);
bool nx_experts_after(struct nx_experts *, uint32_t layer, uint32_t layers, uint32_t tokens);

/* Rows of the token embeddings. */
bool nx_experts_embedding(struct nx_experts *, const int *tokens, uint32_t count, uint8_t *out);

struct nx_expert_stats { uint64_t asked, missed, bytes, stalls, ahead, moved; double seconds, worst; };
struct nx_expert_stats nx_experts_stats(struct nx_experts *, bool reset);

/* The post between the GPU and a thread that serves it. A question takes one
 * letter of the mail: the experts asked for, the answers, and a word the GPU
 * sets if it gave up. Every word has the question's number in its upper half.
 * Up to 15 tokens ask for a list of 8 experts each and get slots; more ask by
 * 256 counts and get a slot for each expert (vulkan/nx_page.comp). */
enum { NX_LETTERS = 128, NX_LETTER = 528, NX_LETTER_ANSWER = 256, NX_LETTER_LATE = 512, NX_LIST_TOKENS = 15,
       NX_MAIL_DEAD = NX_LETTERS * NX_LETTER, NX_MAIL_WORDS = NX_MAIL_DEAD + 16 };

struct nx_pager;
struct nx_pager *nx_pager_start(struct nx_experts *, volatile uint32_t *mail, uint32_t layers);
void nx_pager_stop(struct nx_pager *);

/* Announces the next question, before the GPU can ask it: where its letter
 * starts, and its number. False once anything has failed. */
bool nx_pager_ask(struct nx_pager *, uint32_t layer, uint32_t tokens, uint32_t *at, uint32_t *number);
uint32_t nx_pager_behind(const struct nx_pager *); /* questions not yet answered */
bool nx_pager_ok(const struct nx_pager *);         /* every answer was good and in time */

/* What everyone is doing, for when something has stopped. */
void nx_experts_report(struct nx_experts *, FILE *to);
void nx_pager_report(const struct nx_pager *, FILE *to);

#endif
