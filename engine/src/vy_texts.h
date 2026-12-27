/* What a model has read, kept on the drive: a long text is read once, and not again after a restart or after another text.
 *
 * What a model keeps of a text has two parts. Rows: so many bytes for every token, which stay as they are once the next
 * token is there. And a state, which every token changes. So a folder has two kinds of files:
 *
 *   KEY-NAME.rows  the rows of VY_TEXT_PIECE tokens. NAME is a hash of all tokens up to their end, so texts that begin
 *                  alike share these files, and a text that has grown only adds new ones.
 *   KEY-NAME.mark  a place in a text where a model can go on: the tokens up to there, the state, the rows since the last
 *                  piece, and the names of the pieces.
 *
 * A file gets its name when it is complete, and every 4 MiB have a checksum, so one that was cut off is never used. The
 * texts that were not used for longest go when the folder is full.
 *
 * One thread at a time may use a folder. The functions of a vy_text_memory are called by several.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_TEXTS_H
#define VY_TEXTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { VY_TEXT_PIECE = 4096, VY_TEXT_ARRAYS = 128 };

struct vy_text_shape {
    uint64_t key; /* the model, and how its rows are laid out: files with another key are not for it */
    uint32_t arrays; /* none: all that a model keeps is in the state */
    struct { uint32_t bytes, tokens; } array[VY_TEXT_ARRAYS]; /* bytes for every so many tokens, a divisor of VY_TEXT_PIECE */
};

/* Copies to or from the model's memory. A place among the rows counts from the first token's. */
struct vy_text_memory {
    bool (*rows)(void *of, uint32_t array, uint64_t at, void *data, size_t bytes, bool load);
    bool (*state)(void *of, uint64_t at, void *data, size_t bytes, bool load);
    void *of;
};

struct vy_text {
    const int *tokens;
    uint32_t count;
    const char *written; /* the tokens as text, by which they are found again */
    size_t bytes;
    const void *more;    /* anything that is wanted back with it */
    uint32_t more_bytes;
    uint64_t state;      /* bytes of the state */
    bool shared;         /* several texts begin like this: kept beside longer ones */
};

struct vy_mark {
    uint32_t count, pieces, more_bytes;
    bool shared, ours;           /* ours: of the shape the folder was opened with */
    uint64_t key, bytes, state;  /* bytes: the written text's */
    uint64_t used, size;         /* seconds since 1970, and what the file takes */
    uint8_t name[16], text[32], (*piece)[16];
    uint64_t more_sum;
    bool seen;                   /* for the caller */
};

struct vy_texts;
typedef bool (*vy_text_stop)(void *);

/* Makes the folder if there is none, and keeps it below most bytes. */
struct vy_texts *vy_texts_open(const char *folder, uint64_t most, const struct vy_text_shape *);
void vy_texts_close(struct vy_texts *);

/* Saves what is not on the drive yet. With only_rows no mark is made, just the whole pieces: that much less is left to do
 * later. stop is asked every 4 MiB, and may be NULL. */
enum vy_text_result { VY_TEXT_FAILED, VY_TEXT_STOPPED, VY_TEXT_SAVED };
enum vy_text_result vy_texts_save(struct vy_texts *, const struct vy_text *, const struct vy_text_memory *, bool only_rows,
                                  vy_text_stop stop, void *of);
/* Bytes vy_texts_save() would write now. */
uint64_t vy_texts_missing(struct vy_texts *, const struct vy_text *, bool only_rows);

/* The longest saved beginning of a written text that has more than so many tokens, or NULL. */
struct vy_mark *vy_texts_find(struct vy_texts *, const char *written, size_t bytes, uint32_t more_than);
/* A mark's tokens, to be freed, or NULL if its file is damaged: then it is gone. */
int *vy_texts_tokens(struct vy_texts *, struct vy_mark *);
/* What was saved with it as more, the same way. */
void *vy_texts_more(struct vy_texts *, struct vy_mark *);
/* Brings rows and state back, with several threads. The rows of the first have tokens are there already, or 0. False if a
 * file is damaged: then the mark is gone. */
bool vy_texts_load(struct vy_texts *, struct vy_mark *, const struct vy_text_memory *, uint32_t have);

/* With how many tokens both this text and a saved one begin. Only counted from VY_TEXT_PIECE on. */
uint32_t vy_texts_common(struct vy_texts *, const int *tokens, uint32_t count);

/* All marks, the one used last first, until each() says no. It must not save or load. */
void vy_texts_each(struct vy_texts *, bool (*each)(void *of, struct vy_mark *), void *of);
uint64_t vy_texts_bytes(const struct vy_texts *);
/* Delete the files, of all models: in a folder that is open here, and in one that nobody has open. */
void vy_texts_forget(struct vy_texts *);
void vy_texts_clear(const char *folder);

#endif
