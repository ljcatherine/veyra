// SPDX-License-Identifier: GPL-3.0-or-later
#include "screen/theme.hpp"

#include <cmath>
#include <span>

namespace veyra::ui {

std::string with_commas(unsigned long long v) {
    std::string s = std::to_string(v);
    for (int i = (int) s.size() - 3; i > 0; i -= 3) s.insert((size_t) i, ",");
    return s;
}

std::string duration(double s) {
    const long t = (long) s;
    return t < 60 ? fmt("%ld s", t) : t < 3600 ? fmt("%ld min", t / 60) : fmt("%ld h %02ld min", t / 3600, t / 60 % 60);
}

void blade(DrawList & l, const float (*xy)[2], int count, float x, float y, float scale, Color c) {
    float p[16];
    for (int i = 0; i < count; i++) p[2 * i] = x + xy[i][0] * scale, p[2 * i + 1] = y + xy[i][1] * scale;
    l.polygon(p, count, c);
    if (c.a < 0.98f) return;  // a second layer of a see-through colour would show
    for (int i = 0; i < count; i++) {
        const int j = (i + 1) % count;
        l.line(p[2 * i], p[2 * i + 1], p[2 * j], p[2 * j + 1], 1.2f, c);
    }
}

void logo(DrawList & l, float x, float y, float width, Color left, Color right) {
    const float a[4][2] = { { 0, 0 }, { 71, 39 }, { 120, 126 }, { 120, 156 } };
    const float b[4][2] = { { 240, 0 }, { 169, 39 }, { 120, 126 }, { 120, 156 } };
    blade(l, a, 4, x, y, width / kLogoW, left);
    blade(l, b, 4, x, y, width / kLogoW, right);
}

float wordmark(DrawList & l, float x, float y, float h, Color c, float shown) {
    // The strokes of assets/brand/wordmark-on-dark.svg on its grid, 48 high; {x1, y1, x2, y2}.
    static constexpr float V[][4] = { { 0, 0, 21, 48 }, { 21, 48, 42, 0 } };
    static constexpr float E[][4] = { { 112, 3.5f, 81.5f, 3.5f }, { 81.5f, 3.5f, 81.5f, 44.5f }, { 81.5f, 44.5f, 112, 44.5f }, { 81.5f, 24, 108, 24 } };
    static constexpr float Y[][4] = { { 146, 0, 168, 26 }, { 168, 26, 190, 0 }, { 168, 26, 168, 48 } };
    static constexpr float R[][4] = { { 226, 48, 226, 3.5f }, { 226, 3.5f, 250, 3.5f }, { 250, 3.5f, 258.6f, 7.1f }, { 258.6f, 7.1f, 262.2f, 15.7f }, { 262.2f, 15.7f, 258.6f, 24.4f }, { 258.6f, 24.4f, 250, 28 }, { 250, 28, 226, 28 }, { 246, 28, 262, 48 } };
    static constexpr float A[][4] = { { 296, 48, 317, 0 }, { 317, 0, 338, 48 } };
    const std::span<const float[4]> letters[] = { V, E, Y, R, A };
    const float u = h / 48;
    for (int i = 0; i < 5; i++) {
        const float t = tween::cubic_out(shown - (float) i), dy = (1 - t) * h * 0.35f;
        if (t <= 0) break;
        for (const auto & s : letters[i]) l.line(x + s[0] * u, y + s[1] * u + dy, x + s[2] * u, y + s[3] * u + dy, 7 * u, c.with_alpha(t));
    }
    return 338 * u;
}

void panel(DrawList & l, const Rect & r, bool raised) { l.bordered_rect(r, kRadius, raised ? kRaised : kPanel, 1.5f, kEdge); }

void focus_ring(DrawList & l, const Rect & r, float strength, float radius) {
    if (strength <= 0.01f) return;
    for (int i = 0; i < 5; i++) {  // a halo outside only: a filled glow would wash over what the card shows
        const float out = 7 + 4 * (float) i;
        l.bordered_rect(r.inset(-out), radius + out, kIndigo.with_alpha(0), 4, kIndigo.with_alpha(0.20f * strength * (1 - (float) i / 5)));
    }
    l.bordered_rect(r.inset(-5), radius + 5, kIndigo.with_alpha(0), 3, kIndigo.with_alpha(strength));
}

void label(DrawList & l, const Fonts & f, std::string_view s, float x, float y, Color c) { text(l, f.semibold, s, x, y, 20, c, Align::left, 1.2f); }

void bar(DrawList & l, const Rect & r, float v, Color c) {
    l.rounded_rect(r, r.h / 2, kEdge);
    v = std::clamp(v, 0.0f, 1.0f);
    if (v > 0) l.rounded_rect({ r.x, r.y, std::max(r.h, r.w * v), r.h }, r.h / 2, c);
}

void spinner(DrawList & l, float cx, float cy, float radius, float time) {
    l.ring(cx, cy, radius, radius * 0.14f, kEdge);
    l.arc(cx, cy, radius, radius * 0.14f, time * 4.2f, 1.7f, kIndigo);
}

void icon(DrawList & l, Icon i, float x, float y, float size, Color c) {
    // Strokes on a 24 x 24 grid; a pen lift starts a new one.
    constexpr float up = -1;
    static constexpr float home[] = { 3, 11, 12, 3, 21, 11, up, 6, 9, 6, 20, 18, 20, 18, 9 };
    static constexpr float chat[] = { 3, 4, 21, 4, 21, 16, 12, 16, 7, 21, 7, 16, 3, 16, 3, 4, up, 8, 10, 16, 10 };
    static constexpr float history[] = { 12, 2.5f, 20.5f, 7, 20.5f, 17, 12, 21.5f, 3.5f, 17, 3.5f, 7, 12, 2.5f, up, 12, 7, 12, 12.5f, 16, 14.5f };
    static constexpr float models[] = { 12, 2.5f, 20.5f, 7, 20.5f, 17, 12, 21.5f, 3.5f, 17, 3.5f, 7, 12, 2.5f, up, 3.5f, 7, 12, 11.5f, 20.5f, 7, up, 12, 11.5f, 12, 21.5f };
    static constexpr float performance[] = { 3, 18, 9, 10, 13, 14, 21, 5, up, 15, 5, 21, 5, 21, 11 };
    static constexpr float system[] = { 7, 7, 17, 7, 17, 17, 7, 17, 7, 7, up, 10, 3, 10, 7, up, 14, 3, 14, 7, up, 10, 17, 10, 21, up, 14, 17, 14, 21, up, 3, 10, 7, 10, up, 3, 14, 7, 14, up, 17, 10, 21, 10, up, 17, 14, 21, 14 };
    static constexpr float network[] = { 12, 3, 15, 6, 12, 9, 9, 6, 12, 3, up, 12, 9, 12, 13, 5, 13, 5, 16, up, 12, 13, 19, 13, 19, 16, up, 2.5f, 16, 7.5f, 16, 7.5f, 21, 2.5f, 21, 2.5f, 16, up, 16.5f, 16, 21.5f, 16, 21.5f, 21, 16.5f, 21, 16.5f, 16 };
    static constexpr float diagnostics[] = { 2.5f, 12, 7, 12, 10, 4, 14, 20, 17, 12, 21.5f, 12 };
    static constexpr float settings[] = { 3, 6, 21, 6, up, 15, 3, 15, 9, up, 3, 12, 21, 12, up, 8, 9, 8, 15, up, 3, 18, 21, 18, up, 17, 15, 17, 21 };
    static constexpr float download[] = { 12, 3, 12, 15, up, 7, 10, 12, 15, 17, 10, up, 4, 17, 4, 21, 20, 21, 20, 17 };
    static constexpr float search[] = { 10, 3, 15, 5, 17, 10, 15, 15, 10, 17, 5, 15, 3, 10, 5, 5, 10, 3, up, 15, 15, 21, 21 };
    std::span<const float> s;
    switch (i) {
        case Icon::home: s = home; break;
        case Icon::chat: s = chat; break;
        case Icon::history: s = history; break;
        case Icon::models: s = models; break;
        case Icon::performance: s = performance; break;
        case Icon::system: s = system; break;
        case Icon::network: s = network; break;
        case Icon::diagnostics: s = diagnostics; break;
        case Icon::settings: s = settings; break;
        case Icon::download: s = download; break;
        case Icon::search: s = search; break;
        case Icon::about: logo(l, x, y + size * 0.18f, size, c, c); return;
    }
    const float u = size / 24;
    float px = -1, py = 0;
    for (size_t k = 0; k < s.size();) {
        if (s[k] == up) { px = -1, k++; continue; }
        if (px >= 0) l.line(x + px * u, y + py * u, x + s[k] * u, y + s[k + 1] * u, 2.1f * u, c);
        px = s[k], py = s[k + 1], k += 2;
    }
}

}  // namespace veyra::ui
