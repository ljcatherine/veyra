// Random numbers from the processor: the console gives a title none (libSceRandom is not there), and the SDK's arc4random
// only counts on from the clock.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstring>
#include <immintrin.h>

namespace veyra {

// False if the processor gives none. Some Zen 2 processors answer with all ones after a sleep.
__attribute__((target("rdrnd"))) inline bool random_bytes(void * to, size_t bytes) {
    unsigned long long last = 0;
    size_t tries = 0;
    for (size_t at = 0; at < bytes;) {
        unsigned long long word = 0;
        if (++tries > 100 + bytes) {
            return false;
        }
        if (!_rdrand64_step(&word) || word == 0 || word == ~0ull || word == last) {
            continue;
        }
        const size_t n = bytes - at < sizeof(word) ? bytes - at : sizeof(word);
        std::memcpy((char *) to + at, &word, n);
        at += n;
        last = word;
    }
    return true;
}

}  // namespace veyra
