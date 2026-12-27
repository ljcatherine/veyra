/* Which of two versions is the newer one, for the notices of the app and of veyra version.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_NEWER_H
#define VY_NEWER_H

#include <stdio.h>

/* Where new versions come out. GitHub's answer has the newest one, without those marked as tests, as its tag_name. */
#define VY_NEWEST_VERSION "https://api.github.com/repos/ljcatherine/veyra/releases/latest"
#define VY_RELEASES "github.com/ljcatherine/veyra/releases"

/* Whether a, such as "v1.3.0", is newer than b. What is not a version is not newer. */
static inline int vy_newer(const char *a, const char *b) {
    int x[3] = {0}, y[3] = {0};
    if (sscanf(a + (*a == 'v'), "%d.%d.%d", x, x + 1, x + 2) < 2 || sscanf(b + (*b == 'v'), "%d.%d.%d", y, y + 1, y + 2) < 2) return 0;
    for (int i = 0; i < 3; i++) if (x[i] != y[i]) return x[i] > y[i];
    return 0;
}

#endif
