/* What a server in this process is doing, for a screen beside it (the PS5 app). Counters since the model was loaded.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_STATUS_H
#define VY_STATUS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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
};
void vy_server_status(struct vy_status *out);
/* Asks the server to end: it finishes what it is doing, closes the model and returns from its main function. */
void vy_server_stop(void);

#ifdef __cplusplus
}
#endif
#endif
