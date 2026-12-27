/* Experts that do not all fit in memory.
 *
 * vy_pack.h copies a GGUF's experts, once, into pieces of at most 512 MiB: gate,
 * up and down of an expert together, in the layout the GPU kernels read. The
 * console answers random reads of such pieces in parallel, which it does not for
 * one large file (docs/ENGINE.md). The table of token embeddings is there too,
 * for the same reason. model.gguf in the same folder is the rest of the model, so
 * the original file is not needed any more.
 *
 * At run time layers with records of one size share slots in GPU memory. The
 * GPU asks for the experts it chose, vy_experts_need() gives their slots, and
 * reads those that are missing over the ones used least. In a large batch
 * almost every expert is used, so the missing ones pass through a spare buffer
 * instead. Memory that only batches need can be lent to experts in between.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_EXPERTS_H
#define VY_EXPERTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum { VY_EXPERTS = 256, VY_EXPERT_LAYERS = 64, VY_EXPERT_PIECE = 512 << 20, VY_EXPERT_ALIGN = 4096 };
#define VY_EXPERT_GROUP (3ull << 30) /* a buffer of slots is smaller. With lent memory behind it, it must stay below 4 GiB */

struct vy_expert_layer {
    uint32_t type[3], bytes[3]; /* of the gate, up and down parts */
    uint32_t record, pad;       /* bytes from one expert to the next */
    uint64_t offset;            /* of the first record */
    uint16_t order[VY_EXPERTS]; /* the expert in each place, most used first */
    float use[VY_EXPERTS];      /* how often a token uses each expert, by calibration */
};

struct vy_expert_header { /* the start of the first piece */
    char magic[8]; /* "NXEXPRT1" */
    uint32_t header_bytes, layers;
    uint64_t model_bytes; /* the size of the GGUF this was made from */
    uint64_t embedding;   /* where the token embeddings start, and their rows */
    uint32_t embedding_type, embedding_row, embedding_rows;
    uint32_t rest;        /* pages of 4096 bytes in model.gguf: the GGUF without its experts */
    struct vy_expert_layer layer[VY_EXPERT_LAYERS];
};

/* Bytes of a block of 256 weights, 0 for types the paged kernels do not read. */
static inline uint32_t vy_expert_block(uint32_t type) {
    switch (type) {
    case 10: return 84;  /* Q2_K */
    case 11: return 110; /* Q3_K */
    case 12: return 144; /* Q4_K */
    case 13: return 176; /* Q5_K */
    case 14: return 210; /* Q6_K */
    case 16: return 66;  /* IQ2_XXS */
    case 17: return 74;  /* IQ2_XS */
    case 18: return 98;  /* IQ3_XXS */
    case 21: return 110; /* IQ3_S */
    case 22: return 82;  /* IQ2_S */
    case 23: return 136; /* IQ4_XS */
    case 29: return 56;  /* IQ1_M */
    case 42: return 72;  /* Q2_0: four blocks of 64 */
    default: return 0;
    }
}

struct vy_experts;
struct vy_experts *vy_experts_open(const char *folder, uint64_t model_bytes);
void vy_experts_close(struct vy_experts *);
const struct vy_expert_header *vy_experts_header(const struct vy_experts *);
uint64_t vy_experts_mark(const struct vy_experts *); /* differs from that of other experts: a sample of every layer */

/* A layer that only ever runs for one token at a time, as a draft layer does,
 * gets so many slots and needs no spare room. Call it before the next two. */
void vy_experts_alone(struct vy_experts *, uint32_t layer, uint32_t slots);

/* Shares budget bytes out among the first layers layers, so that the uses
 * expected to miss are fewest, and at most spare bytes of one layer miss.
 * Returns the bytes the slots take: more than budget if that is too small. */
uint64_t vy_experts_plan(struct vy_experts *, uint32_t layers, uint64_t budget, uint64_t spare);

/* A plan puts every layer in a group with a buffer of its own. Slots of a group
 * are numbered through all its layers: so many for good, and those bytes. */
uint32_t vy_experts_group(const struct vy_experts *, uint32_t layer);
uint32_t vy_experts_slots(const struct vy_experts *, uint32_t layer);
uint64_t vy_experts_bytes(const struct vy_experts *, uint32_t group); /* 0 for a group there is not */

/* The same for slots and both spare buffers together: finds the spare size
 * that lets the fewest uses miss. Returns it, or 0 if budget is too small. */
uint64_t vy_experts_fit(struct vy_experts *, uint32_t layers, uint64_t budget);

/* Up to so many tokens ask for their experts one by one, and all of them have to
 * be in slots at once: VY_LIST_TOKENS, or VY_LIST_TOKENS_SMALL where the plan
 * found no memory for more. A few larger steps go the way of a prompt. */
uint32_t vy_experts_list_tokens(const struct vy_experts *);

/* The memory of a group's slots, and the two spare buffers. What a group has
 * beyond vy_experts_bytes() are slots only while it is lent, apart from a part
 * that is kept. The spare buffers may be there. */
bool vy_experts_place(struct vy_experts *, uint32_t group, uint8_t *memory, uint64_t bytes);
void vy_experts_keep(struct vy_experts *, uint32_t group, uint64_t from, uint64_t bytes);
void vy_experts_spare(struct vy_experts *, uint8_t *a, uint8_t *b, uint64_t bytes);

/* Lends the memory of batches to experts, or takes it back: before the first
 * step of up to 15 tokens, and before anything of a batch is written. The GPU
 * must be idle, and the pager must have answered everything. */
bool vy_experts_lend(struct vy_experts *, bool on);

/* Waits until nothing writes to that memory any more, so that it can go. */
void vy_experts_quiet(struct vy_experts *);

/* Fills every slot with the most used experts. */
bool vy_experts_load(struct vy_experts *);

/* The slots of count experts a few tokens chose, with every one of them there. */
bool vy_experts_need(struct vy_experts *, uint32_t layer, const uint16_t *ids, uint32_t count, uint16_t *slots);

/* The slot of every expert a batch used, uses[e] times each. Slots from
 * vy_experts_slots() on are in spare buffer layer % 2, not in lent memory. Then call
 * vy_experts_after() to read ahead for the next layer. */
bool vy_experts_batch(struct vy_experts *, uint32_t layer, uint32_t tokens, const uint32_t uses[VY_EXPERTS], uint16_t slots[VY_EXPERTS]);
bool vy_experts_after(struct vy_experts *, uint32_t layer, uint32_t layers, uint32_t tokens);

/* Rows of the token embeddings. */
bool vy_experts_embedding(struct vy_experts *, const int *tokens, uint32_t count, uint8_t *out);

struct vy_expert_stats { uint64_t asked, missed, bytes, stalls, ahead, moved; double seconds, worst; };
struct vy_expert_stats vy_experts_stats(struct vy_experts *, bool reset);

/* The post between the GPU and a thread that serves it. A question takes one
 * letter of the mail: the experts asked for, the answers, and a word the GPU
 * sets if it gave up. Every word has the question's number in its upper half.
 * Up to vy_experts_list_tokens() tokens ask for a list of 8 experts each and get slots; more ask by
 * 256 counts and get a slot for each expert (vulkan/vy_page.comp). */
enum { VY_LETTERS = 128, VY_LETTER = 528, VY_LETTER_ANSWER = 256, VY_LETTER_LATE = 512, VY_LIST_TOKENS = 15, VY_LIST_TOKENS_SMALL = 7,
       VY_MAIL_DEAD = VY_LETTERS * VY_LETTER, VY_MAIL_WORDS = VY_MAIL_DEAD + 16 };

struct vy_pager;
struct vy_pager *vy_pager_start(struct vy_experts *, volatile uint32_t *mail, uint32_t layers);
void vy_pager_stop(struct vy_pager *);

/* Announces the next question, before the GPU can ask it: where its letter
 * starts, and its number. False once anything has failed. */
bool vy_pager_ask(struct vy_pager *, uint32_t layer, uint32_t tokens, uint32_t *at, uint32_t *number);
uint32_t vy_pager_behind(const struct vy_pager *); /* questions not yet answered */
bool vy_pager_ok(const struct vy_pager *);         /* every answer was good and in time */

/* The last question of up to 15 tokens of a layer, for a trial that guesses it (vy_guess.inc): the experts asked for, which of
 * all were in memory, when it had come and when they were all there. */
struct vy_need {
    uint32_t count;
    uint16_t ids[8 * VY_LIST_TOKENS];
    bool here[VY_EXPERTS];
    double asked, answered;
};
const struct vy_need *vy_experts_watch(struct vy_experts *); /* of every layer from now on, or NULL */

/* What everyone is doing, for when something has stopped. */
void vy_experts_report(struct vy_experts *, FILE *to);
void vy_pager_report(const struct vy_pager *, FILE *to);

#endif
