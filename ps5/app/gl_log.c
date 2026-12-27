/* What the screen's driver says, each kind of line a few times at most. It reports its own speed without end, into the
 * app's log, whose writes can get slow (docs/ENGINE.md). build.sh puts these in the place of the driver's printf and
 * fprintf.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum { KINDS = 512, TIMES = 8 };

static bool said_enough(const char *format) {
    static struct { _Atomic(const char *) format; atomic_uint times; } kinds[KINDS];
    const unsigned at = (unsigned)(((uintptr_t)format * 0x9e3779b97f4a7c15u) >> 55);
    for (unsigned i = 0; i < KINDS; i++) {
        const char *known = NULL;
        const unsigned k = (at + i) % KINDS;
        if (atomic_compare_exchange_strong(&kinds[k].format, &known, format) || known == format)
            return atomic_load(&kinds[k].times) >= TIMES || atomic_fetch_add(&kinds[k].times, 1) >= TIMES;
    }
    return true;
}

int veyra_gl_printf(const char *format, ...) {
    if (said_enough(format)) return 0;
    va_list args;
    va_start(args, format);
    const int n = vprintf(format, args);
    va_end(args);
    return n;
}

int veyra_gl_fprintf(FILE *file, const char *format, ...) {
    if ((file == stdout || file == stderr) && said_enough(format)) return 0;
    va_list args;
    va_start(args, format);
    const int n = vfprintf(file, format, args);
    va_end(args);
    return n;
}
