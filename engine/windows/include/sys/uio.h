/* Only the type, for reads that are not made on Windows. SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_WINDOWS_UIO_H
#define VY_WINDOWS_UIO_H
#include <stddef.h>
struct iovec { void *iov_base; size_t iov_len; };
#endif
