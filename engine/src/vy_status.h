/* What a server in this process is doing, for a screen beside it (the PS5 app). Counters since the model was loaded.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_STATUS_H
#define VY_STATUS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { VY_STATUS_SAVING = 1, VY_STATUS_LOADING }; /* a text goes to the drive, or comes from it */

struct vy_status {
    int loaded, busy;           /* it answers; requests at work */
    uint32_t kernels, kernels_made; /* while the GPU's programs are compiled, which happens once: how many there are, and the ones done */
    int context, used;          /* tokens there is room for, and in use after the last request */
    uint64_t cache;             /* bytes the context takes now, which grows with it */
    uint64_t requests, read, written;
    int prompt_read, prompt_size; /* the new tokens of the prompt that is being read, 0 of 0 if none is */
    double prompt_seconds;        /* since it began */
    double read_tps, write_tps; /* of the last prompt and the last answer that were more than a few tokens */
    uint64_t drafts, kept;
    uint32_t experts, held;     /* of the model, and with a place in memory; 0 without paging */
    uint64_t asked, missed, bytes;
    int texts;                  /* one of the above, or 0. Saving also after loaded is 0 again, before the server returns */
    uint64_t texts_done, texts_size; /* bytes of the one that is saved */
};
void vy_server_status(struct vy_status *out);
/* Asks the server to end: it finishes what it is doing, closes the model and returns from its main function. */
void vy_server_stop(void);
/* Deletes the texts that are kept on the drive (vy_texts.h). Waits for one that is being saved or brought back. 0 if the
 * server has no folder for them. Not while the server ends. */
int vy_server_forget(void);

#ifdef __cplusplus
}
#endif
#endif
