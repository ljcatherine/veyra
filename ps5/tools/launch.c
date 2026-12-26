/* A payload for elfldr that starts one title for the user in front of the television. ps5/app/build.sh builds it with
 * TITLE set, ps5/tools/veyra_ps5.py sends it.
 *
 * Based on launch_app() in ps5-payload-dev/shsrv (John Tornblom).
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <stdint.h>
#include <stdio.h>

struct launch_context {
    uint32_t size, user_id, options;
    uint64_t crash_report;
    uint32_t flags;
};
int sceUserServiceInitialize(void *);
int sceUserServiceGetForegroundUser(uint32_t *);
void sceUserServiceTerminate(void);
int sceSystemServiceLaunchApp(const char *, char **, struct launch_context *);

int main(void) {
    struct launch_context c = {.size = sizeof(c)};
    char *args[] = {0};
    int rc = sceUserServiceInitialize(0);
    if (rc == 0 && (rc = sceUserServiceGetForegroundUser(&c.user_id)) == 0) rc = sceSystemServiceLaunchApp(TITLE, args, &c);
    printf("launch %s: 0x%08x\n", TITLE, (unsigned)rc);
    sceUserServiceTerminate();
    return rc < 0;
}
