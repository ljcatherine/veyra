/* SHA-256 that can be put away and gone on with: the state is plain bytes. Uses the processor's instructions for it
 * if the compiler may.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VY_SHA256_H
#define VY_SHA256_H

#include <stdint.h>
#include <string.h>
#if defined(__SHA__) && defined(__SSE4_1__)
#include <immintrin.h>
#endif

struct vy_sha256 {
    uint32_t h[8];
    uint64_t bytes;
    uint8_t rest[64]; /* bytes % 64 of them wait for a whole block */
};

static const uint32_t vy_sha256_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

static inline void vy_sha256_init(struct vy_sha256 *s) {
    static const uint32_t first[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memset(s, 0, sizeof *s);
    memcpy(s->h, first, sizeof first);
}

#if defined(__SHA__) && defined(__SSE4_1__)
static inline void vy_sha256_blocks(uint32_t h[8], const uint8_t *p, size_t n) {
    const __m128i swap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)h), 0xb1), b = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(h + 4)), 0x1b);
    __m128i a = _mm_alignr_epi8(t, b, 8); /* ABEF */
    b = _mm_blend_epi16(b, t, 0xf0);      /* CDGH */
    for (; n; n--, p += 64) {
        const __m128i a0 = a, b0 = b;
        __m128i w[4];
        for (int i = 0; i < 4; i++) w[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 16 * i)), swap);
        for (int i = 0; i < 16; i++) {
            if (i >= 4) {
                const __m128i x = _mm_add_epi32(_mm_sha256msg1_epu32(w[i & 3], w[(i + 1) & 3]), _mm_alignr_epi8(w[(i + 3) & 3], w[(i + 2) & 3], 4));
                w[i & 3] = _mm_sha256msg2_epu32(x, w[(i + 3) & 3]);
            }
            const __m128i k = _mm_add_epi32(w[i & 3], _mm_loadu_si128((const __m128i *)(vy_sha256_k + 4 * i)));
            b = _mm_sha256rnds2_epu32(b, a, k);
            a = _mm_sha256rnds2_epu32(a, b, _mm_shuffle_epi32(k, 0x0e));
        }
        a = _mm_add_epi32(a, a0), b = _mm_add_epi32(b, b0);
    }
    t = _mm_shuffle_epi32(a, 0x1b), b = _mm_shuffle_epi32(b, 0xb1);
    _mm_storeu_si128((__m128i *)h, _mm_blend_epi16(t, b, 0xf0));
    _mm_storeu_si128((__m128i *)(h + 4), _mm_alignr_epi8(b, t, 8));
}
#else
static inline uint32_t vy_sha256_turn(uint32_t x, int n) { return x >> n | x << (32 - n); }
static inline void vy_sha256_blocks(uint32_t h[8], const uint8_t *p, size_t n) {
    for (; n; n--, p += 64) {
        uint32_t w[64], v[8];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + w[i - 7] + (vy_sha256_turn(w[i - 15], 7) ^ vy_sha256_turn(w[i - 15], 18) ^ w[i - 15] >> 3) +
                   (vy_sha256_turn(w[i - 2], 17) ^ vy_sha256_turn(w[i - 2], 19) ^ w[i - 2] >> 10);
        memcpy(v, h, sizeof v);
        for (int i = 0; i < 64; i++) {
            const uint32_t a = v[7] + (vy_sha256_turn(v[4], 6) ^ vy_sha256_turn(v[4], 11) ^ vy_sha256_turn(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) +
                               vy_sha256_k[i] + w[i];
            const uint32_t b = (vy_sha256_turn(v[0], 2) ^ vy_sha256_turn(v[0], 13) ^ vy_sha256_turn(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            memmove(v + 1, v, 7 * sizeof *v);
            v[4] += a, v[0] = a + b;
        }
        for (int i = 0; i < 8; i++) h[i] += v[i];
    }
}
#endif

static inline void vy_sha256_add(struct vy_sha256 *s, const void *data, size_t n) {
    const uint8_t *p = data;
    const size_t have = s->bytes % 64;
    s->bytes += n;
    if (have) {
        const size_t some = n < 64 - have ? n : 64 - have;
        memcpy(s->rest + have, p, some);
        p += some, n -= some;
        if (have + some < 64) return;
        vy_sha256_blocks(s->h, s->rest, 1);
    }
    vy_sha256_blocks(s->h, p, n / 64);
    memcpy(s->rest, p + n / 64 * 64, n % 64);
}

static inline void vy_sha256_end(struct vy_sha256 s, uint8_t out[32]) {
    uint8_t last[72] = {0x80};
    const uint64_t bits = s.bytes * 8;
    const size_t pad = (s.bytes % 64 < 56 ? 56 : 120) - s.bytes % 64;
    for (int i = 0; i < 8; i++) last[pad + (size_t)i] = (uint8_t)(bits >> (56 - 8 * i));
    vy_sha256_add(&s, last, pad + 8);
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(s.h[i / 4] >> (24 - 8 * (i % 4)));
}

#endif
