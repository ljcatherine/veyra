// The QR code of https://github.com/ljcatherine/veyra, for the phone of whoever wants to star it: version 3, correction M,
// mask 7, made with segno. A row a number, its first dot in the highest of 29 bits. manage_test.cpp reads it back.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>

namespace veyra::ui {

constexpr int kStarCode = 29;  // dots a side
constexpr std::uint32_t kStarRows[kStarCode] = {
    0x1fce567f, 0x10402941, 0x174d1a5d, 0x174ca65d, 0x1742705d, 0x10582741, 0x1fd5557f, 0x00049a00, 0x12de42a0, 0x0a319149,
    0x1a55d79e, 0x0c93a216, 0x086e6bcb, 0x178bcb80, 0x11e7c97f, 0x08923dca, 0x11f98922, 0x0019d5e9, 0x11d65cb3, 0x01b349b3,
    0x124c03f4, 0x00115317, 0x1fc21552, 0x105a551e, 0x174c39f3, 0x1759137e, 0x1745831d, 0x10447b92, 0x1fd909fa,
};
constexpr bool star_dot(int row, int at) { return kStarRows[row] >> (kStarCode - 1 - at) & 1; }

}  // namespace veyra::ui
