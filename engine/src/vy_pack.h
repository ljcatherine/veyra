/* Makes the folder that vy_experts.h reads from a GGUF, also while the GGUF is still on its way.
 *
 * The experts go into pieces of 512 MiB (vy_experts.h), gate, up and down of one together, in the layout the GPU
 * kernels read. Everything else goes into model.gguf in the same folder: the original header with other offsets, and
 * the tensors that stay in memory. So the console never needs room for the original file.
 *
 * Bytes are given in the order of the file, in pieces of any size, and every byte is written to its last place at
 * once. After vy_pack_keep() all of it survives an end of the program, and vy_pack_open() goes on from there. A folder
 * is a model only once vy_pack_close() has found it whole: until then its first piece has another name.
 *
 * The same code saves files as they are, and cuts the table of n-grams into the pieces vy_table.h reads.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_PACK_H
#define VY_PACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum vy_pack_kind {
    VY_PACK_EXPERTS, /* path becomes a folder with the model */
    VY_PACK_PIECES,  /* path becomes a folder with the file's bytes in pieces */
    VY_PACK_FILE,    /* path becomes the file */
};
enum vy_pack_end {
    VY_PACK_LATER,  /* leave what was kept */
    VY_PACK_READY,  /* everything has come: give the files their names */
    VY_PACK_FORGET, /* delete everything */
};
enum { VY_PACK_WHY = 200 }; /* room for a reason, in words for the user */

/* What the start of a GGUF tells. */
struct vy_pack_about {
    enum vy_pack_kind kind; /* what it should become: a pack if it is a Qwen4 with experts, pieces if it holds nothing but the
                             * n-grams. Known as soon as the header is whole, also when it cannot become a pack */
    uint64_t header;  /* bytes before the tensors */
    uint64_t rest;    /* bytes of model.gguf */
    uint64_t experts; /* bytes of the pieces */
    uint64_t embeddings; /* bytes of the token embeddings, which are in both and are read from the drive */
    uint64_t record;  /* bytes of the largest expert outside the draft layer */
    uint32_t layers;  /* with experts, a draft layer included */
    uint32_t type[3]; /* what most gates, ups and downs are read as */
    bool drafts;      /* the last layer is a draft layer */
    bool table;       /* the n-grams are in the file as well */
};

/* 1 if a file of so many bytes that starts like this can become a pack, 0 if more of the start is needed to say, and
 * -1 if it cannot, with the reason, or is not one. */
int vy_pack_look(const void *start, size_t have, uint64_t file_bytes, struct vy_pack_about *, char why[VY_PACK_WHY]);

struct vy_pack;
struct vy_pack_how {
    enum vy_pack_kind kind;
    uint64_t file_bytes;
    const char *tag;    /* names the file, at most 95 bytes. NULL: nothing is hashed or kept, a restart starts anew */
    const char *counts; /* a text file with a line of 256 numbers a layer: how often each expert is used. NULL: as known */
    bool table;         /* n-grams in the file become path-ngram, unless that is there. Else they are left out */
    int threads;        /* to help with the experts, 0 for none */
    bool layers;        /* hold the experts of a layer in memory until all are there, about 350 MiB, and write them in one go.
                         * A drive takes that many times faster than single experts, each at its own place */
};
struct vy_pack *vy_pack_open(const char *path, const struct vy_pack_how *, char why[VY_PACK_WHY]);
uint64_t vy_pack_done(const struct vy_pack *); /* the byte of the file to go on with */
uint64_t vy_pack_kept(const struct vy_pack *); /* the same after a restart, as of the last vy_pack_keep() */
bool vy_pack_bytes(struct vy_pack *, const void *data, size_t bytes);
bool vy_pack_keep(struct vy_pack *);
bool vy_pack_hash(struct vy_pack *, uint8_t sha256[32]); /* false before the last byte, and without a tag */
const char *vy_pack_why(const struct vy_pack *);
bool vy_pack_close(struct vy_pack *, enum vy_pack_end); /* frees it in any case */

/* Deletes what an unfinished run left at this path, without opening it. */
void vy_pack_forget(const char *path, enum vy_pack_kind);

/* The same from a file on the drive. progress may be NULL, and stops it by returning false. */
bool vy_pack_file(const char *model, const char *path, const struct vy_pack_how *, bool (*progress)(void *, uint64_t done, uint64_t all),
                  void *arg, char why[VY_PACK_WHY]);

/* For the command line. counts and table as above. They print what they do, and return 0 or 1. */
int vy_experts_pack(const char *model, const char *counts, const char *folder, bool table);
int vy_table_pack(const char *table, const char *folder);

#endif
