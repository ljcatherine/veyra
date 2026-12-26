// Veyra's look on the TV: colours, type sizes, the logo's geometry and the few shapes every screen is made of.
// All sizes are pixels of the 1920 x 1080 canvas; text is never smaller than 20, to be read from a sofa.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "core/tween.hpp"
#include "gfx/draw_list.hpp"
#include "ui/fonts.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>

namespace veyra::ui {

using hui::gfx::Align;
using hui::gfx::Color;
using hui::gfx::DrawList;
using hui::gfx::Rect;
using hui::ui::FontRef;
using hui::ui::Fonts;
namespace tween = hui::tween;

inline const Color kObsidian = Color::rgb(0x0B0F17);
inline const Color kPanel    = Color::rgb(0x121826);
inline const Color kRaised   = Color::rgb(0x1A2133);
inline const Color kEdge     = Color::rgb(0x252E45);
inline const Color kInk      = Color::rgb(0xEEF0F8);
inline const Color kMuted    = Color::rgb(0xA3ABC2);  // 7.9:1 on obsidian
inline const Color kFaint    = Color::rgb(0x7680A0);  // 4.7:1 on obsidian, labels only
inline const Color kIndigo   = Color::rgb(0x818CF8);
inline const Color kIndigoHi = Color::rgb(0xB4BBFF);
inline const Color kIndigoLo = Color::rgb(0x4F56B8);
inline const Color kGood     = Color::rgb(0x5EE0B5);
inline const Color kWarn     = Color::rgb(0xF6C177);
inline const Color kBad      = Color::rgb(0xFF8A94);

constexpr float kRailX = 48, kRailW = 292;
constexpr float kContentX = 388, kContentW = 1468, kContentY = 148, kContentH = 836;
constexpr float kGap = 20, kRadius = 14;

// The logo: two blades that meet. The left one is points 0 1 2 5, the right one 4 3 2 5.
constexpr float kLogo[6][2] = { { 0, 0 }, { 71, 39 }, { 120, 126 }, { 169, 39 }, { 240, 0 }, { 120, 156 } };
constexpr float kLogoW = 240, kLogoH = 156;

using hui::ui::text;
// One line that ends in an ellipsis when it is wider than `width`.
inline void line_of(DrawList & l, const FontRef & f, const std::string & s, float x, float y, float size, float width, Color c,
                    Align a = Align::left) {
    text(l, f, f.measure(s, size) > width ? f.font->fit(s, size, width) : s, x, y, size, c, a);
}

template <typename... A> std::string fmt(const char * f, A... a) {
    char t[256];
    std::snprintf(t, sizeof(t), f, a...);
    return t;
}
std::string with_commas(unsigned long long v);
std::string duration(double seconds);

// A filled polygon with smooth edges: the kit's mesh is not anti-aliased, a hairline of the same colour is.
void blade(DrawList & l, const float (*xy)[2], int count, float x, float y, float scale, Color c);
void logo(DrawList & l, float x, float y, float width, Color left, Color right);
// V E Y R (Lambda), drawn: the last letter has no bar. `shown` 0..5 letters, for the startup.
float wordmark(DrawList & l, float x, float y, float height, Color c, float shown = 5);

void panel(DrawList & l, const Rect & r, bool raised = false);
void focus_ring(DrawList & l, const Rect & r, float strength, float radius = kRadius);
void label(DrawList & l, const Fonts & f, std::string_view s, float x, float y, Color c = kFaint);
void bar(DrawList & l, const Rect & r, float value, Color c);
void spinner(DrawList & l, float cx, float cy, float radius, float time);

enum class Icon { home, chat, history, models, performance, system, network, diagnostics, settings, about, download, search };
void icon(DrawList & l, Icon i, float x, float y, float size, Color c);

}  // namespace veyra::ui
