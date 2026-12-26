// The picture behind Veyra on the console's home screen: 3840x2160, drawn from the logo's six points and written as the
// BC7 DDS file the console wants. ps5/app/build.sh runs it: background OUT.dds
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kWidth = 3840, kHeight = 2160;
constexpr float kLogo[6][2] = { { 0, 0 }, { 71, 39 }, { 120, 126 }, { 169, 39 }, { 240, 0 }, { 120, 156 } };  // assets/brand/logo.svg
using Colour = std::array<float, 3>;
constexpr Colour kObsidian = { 0x0B, 0x0F, 0x17 }, kIndigo = { 0x81, 0x8C, 0xF8 };

// Distance to the logo's edge in logo units, negative inside.
float logo_distance(float x, float y) {
    float best = 1e9f;
    bool inside = false;
    for (int i = 0, j = 5; i < 6; j = i++) {
        const float ax = kLogo[j][0], ay = kLogo[j][1], bx = kLogo[i][0] - ax, by = kLogo[i][1] - ay;
        const float t = std::clamp(((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by), 0.0f, 1.0f);
        best = std::min(best, std::hypot(x - ax - t * bx, y - ay - t * by));
        if ((kLogo[i][1] > y) != (ay > y) && x < (ax - kLogo[i][0]) * (y - kLogo[i][1]) / (ay - kLogo[i][1]) + kLogo[i][0]) {
            inside = !inside;
        }
    }
    return inside ? -best : best;
}

Colour colour_at(int px, int py) {
    constexpr float scale = 7.0f, left = 1870.0f, top = 470.0f;  // right of the middle, clear of the title and its buttons
    const float x = (px - left) / scale, y = (py - top) / scale;
    const float d = logo_distance(x, y);
    const float glow = std::exp(-std::pow(std::hypot((x - 120) / 190.0f, (y - 70) / 130.0f), 2.0f));
    const float halo = d > 0 ? std::exp(-d / 16.0f) : 1.0f;
    const float fill = std::clamp(0.5f - d * scale, 0.0f, 1.0f);
    const float light = 0.62f + 0.38f * std::clamp(1.0f - y / 156.0f, 0.0f, 1.0f);
    const float mix = std::max(0.17f * glow + 0.10f * halo, fill * light);
    // A little noise, or the dark gradient shows its steps on a television.
    uint32_t h = (uint32_t) px * 374761393u + (uint32_t) py * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    const float noise = ((h >> 16) & 255) / 255.0f - 0.5f;
    Colour out;
    for (int c = 0; c < 3; c++) {
        out[c] = std::clamp(kObsidian[c] + (kIndigo[c] - kObsidian[c]) * mix + noise, 0.0f, 255.0f);
    }
    return out;
}

struct Bits {
    uint8_t * to;
    int at = 0;
    void put(unsigned value, int count) {
        for (int i = 0; i < count; i++, at++) {
            to[at / 8] |= (uint8_t) (((value >> i) & 1) << (at % 8));
        }
    }
};

// BC7's mode 6: one line of 16 steps between two colours, which is all that gradients and one edge need.
void encode(const std::array<Colour, 16> & block, uint8_t * out) {
    static constexpr int weights[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };
    int low[3], high[3];
    for (int c = 0; c < 3; c++) {  // every channel rises towards indigo, so the corners of the box are the line's ends
        float least = 255, most = 0;
        for (const auto & p : block) {
            least = std::min(least, p[c]), most = std::max(most, p[c]);
        }
        low[c] = std::clamp((int) std::floor((least - 1) / 2), 0, 127);  // an end is 2n + 1
        high[c] = std::clamp((int) std::ceil((most - 1) / 2), 0, 127);
    }
    int index[16] = {};
    for (int i = 0; i < 16; i++) {
        float least = 1e9f;
        for (int k = 0; k < 16; k++) {
            float error = 0;
            for (int c = 0; c < 3; c++) {
                const int value = ((64 - weights[k]) * (2 * low[c] + 1) + weights[k] * (2 * high[c] + 1) + 32) >> 6;
                error += (value - block[i][c]) * (value - block[i][c]);
            }
            if (error < least) {
                least = error, index[i] = k;
            }
        }
    }
    if (index[0] > 7) {  // the first index has no top bit
        std::swap(low, high);
        for (int & k : index) {
            k = 15 - k;
        }
    }
    std::memset(out, 0, 16);
    Bits bits{ out };
    bits.put(1u << 6, 7);
    for (int c = 0; c < 3; c++) {
        bits.put((unsigned) low[c], 7), bits.put((unsigned) high[c], 7);
    }
    bits.put(127, 7), bits.put(127, 7), bits.put(3, 2);
    for (int i = 0; i < 16; i++) {
        bits.put((unsigned) index[i], i ? 4 : 3);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: background OUT.dds\n");
        return 2;
    }
    // magic, size, flags (caps, height, width, format, mip count, linear size), height, width, bytes, depth, mips
    uint32_t header[37] = { 0x20534444, 124, 0xA1007, kHeight, kWidth, kWidth * kHeight, 1, 1 };
    header[19] = 32, header[20] = 4, header[21] = 0x30315844;  // the format: "DX10", told below
    header[27] = 0x1000;                                       // a texture
    header[32] = 98, header[33] = 3, header[35] = 1, header[36] = 1;  // BC7, two dimensions, one picture, straight alpha
    std::vector<uint8_t> data((size_t) kWidth * kHeight);
    uint8_t * to = data.data();
    for (int y = 0; y < kHeight; y += 4) {
        for (int x = 0; x < kWidth; x += 4, to += 16) {
            std::array<Colour, 16> block;
            for (int i = 0; i < 16; i++) {
                block[i] = colour_at(x + i % 4, y + i / 4);
            }
            encode(block, to);
        }
    }
    std::FILE * f = std::fopen(argv[1], "wb");
    const bool ok = f && std::fwrite(header, sizeof(header), 1, f) == 1 && std::fwrite(data.data(), data.size(), 1, f) == 1;
    if ((f && std::fclose(f) != 0) || !ok) {
        std::perror(argv[1]);
        return 1;
    }
    return 0;
}
