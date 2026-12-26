// SPDX-License-Identifier: GPL-3.0-or-later
#include "screen/startup.hpp"

#include <cmath>

namespace veyra::ui {

namespace {
constexpr float kX = 960, kY = 462, kWide = 330;  // the logo's centre and width

// A blade on its way in: turned about the point where both meet, out along its own direction, with light behind it.
void flying(DrawList & l, bool left, float t, float alpha) {
    const float way = 1 - tween::quint_out(t), side = left ? -1.0f : 1.0f, scale = kWide / kLogoW;
    const float turn = side * way * 1.15f, c = std::cos(turn), s = std::sin(turn);
    const float ox = 120, oy = 141, out = way * 620;
    const float pts[4][2] = { { left ? 0.0f : 240.0f, 0 }, { left ? 71.0f : 169.0f, 39 }, { 120, 126 }, { 120, 156 } };
    float at[4][2];
    // Both come along the streak: the left one from below, the right one from above.
    const float dx = side * out * 0.84f, dy = -side * out * 0.54f;
    for (int i = 0; i < 4; i++) {
        const float x = pts[i][0] - ox, y = pts[i][1] - oy;
        at[i][0] = ox + x * c - y * s + dx / scale;
        at[i][1] = oy + x * s + y * c + dy / scale;
    }
    const float x0 = kX - kWide / 2, y0 = kY - kLogoH * scale / 2;
    const Color body = hui::gfx::mix(kIndigoHi, kIndigo, tween::smoothstep(t));
    if (way > 0.02f) {
        const float tx = x0 + (at[0][0] + at[3][0]) / 2 * scale, ty = y0 + (at[0][1] + at[3][1]) / 2 * scale;
        for (int k = 0; k < 5; k++) {
            const float len = way * (520 - 70.0f * (float) k);
            l.line(tx, ty, tx + side * len * 0.84f, ty - side * len * 0.54f, 34 - 6.5f * (float) k, kIndigo.with_alpha(0.05f * alpha * std::min(1.0f, way * 3)));
        }
    }
    blade(l, at, 4, x0, y0, scale, body.with_alpha(alpha));
}
}  // namespace

bool Startup::update(float dt) {
    if (!on_) return false;
    const float was = time_, meet = reduced_ ? 0.1f : kJoined;
    time_ += dt;
    if (time_ >= end()) on_ = false;
    return was < meet && time_ >= meet && time_ < leave();
}

void Startup::draw(DrawList & l, const Fonts & f) const {
    if (!on_) return;
    const float t = time_, away = reveal();
    if (away < 1) l.rounded_rect({ 0, 0, 1920, 1080 }, 0, kObsidian.with_alpha(1 - tween::smoothstep(away * 1.5f)));
    if (reduced_) {
        const float a = tween::smoothstep(t / 0.35f) * (1 - away);
        l.push_opacity(a);
        logo(l, kX - kWide / 2, kY - 107, kWide, kIndigo, kIndigo);
        wordmark(l, kX - 204, 660, 58, kInk);
        l.pop_opacity();
        return;
    }
    // The streak: rises from the lower left to the upper right.
    if (t < kJoined) {
        const float head = tween::cubic_in_out(t / 0.8f), tail = tween::cubic_in_out((t - 0.32f) / 0.8f), a = 1 - tween::smoothstep((t - 0.75f) / 0.4f);
        const auto x = [](float k) { return 250 + 1420 * k; };
        const auto y = [](float k) { return 920 - 915 * k; };
        for (int k = 0; k < 3; k++)
            l.line(x(tail), y(tail), x(head), y(head), k == 0 ? 16.0f : k == 1 ? 6.0f : 2.0f, (k == 2 ? kIndigoHi : kIndigo).with_alpha(a * (k == 0 ? 0.08f : k == 1 ? 0.25f : 0.95f)));
        l.glow({ x(head) - 3, y(head) - 3, 6, 6 }, 3, 60, kIndigo.with_alpha(0.5f * a * tween::smoothstep(t / 0.15f)));
    }
    if (t < kAssemble) return;
    const float in = (t - kAssemble) / (kJoined - kAssemble);
    // Leaving, it moves to its place at the top of the rail, where the dashboard draws the same logo.
    const float go = tween::cubic_in_out((t - kLeave) / (kEnd - kLeave));
    const float scale = tween::lerp(1, 56 / kWide, go);
    l.push_transform(scale, kX, kY, (kRailX + 8 + 28 - kX) * go, (71 - kY) * go);
    if (t < kJoined) {
        flying(l, true, in, tween::smoothstep(in * 4));
        flying(l, false, in, tween::smoothstep(in * 4));
    } else {
        const float flash = 1 - tween::smoothstep((t - kJoined) / 0.45f);
        if (flash > 0) l.glow({ kX - 60, kY - 60, 120, 120 }, 60, 260, kIndigo.with_alpha(0.35f * flash));
        const Color c = hui::gfx::mix(kIndigo, Color::rgb(0xFFFFFF), 0.65f * flash);
        logo(l, kX - kWide / 2, kY - kLogoH * kWide / kLogoW / 2, kWide, c, c);
    }
    l.pop_transform();
    const float gone = 1 - tween::smoothstep((t - kLeave) / 0.3f);
    if (gone <= 0) return;
    l.push_opacity(gone);
    wordmark(l, kX - 204, 660, 58, kInk, (t - kJoined + 0.1f) / 0.09f);
    text(l, f.regular, "Intelligence without overhead.", kX, 790, 30, kMuted.with_alpha(tween::smoothstep((t - 1.85f) / 0.3f)), Align::center, 0.6f);
    l.pop_opacity();
}

}  // namespace veyra::ui
