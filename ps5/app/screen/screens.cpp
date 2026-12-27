// How every page looks. Numbers come from Live alone; what was not measured shows a dash, never a guess.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "screen/app_ui.hpp"
#include "screen/rows.hpp"
#include "version.hpp"
#include "screen/star_code.hpp"
#include "updates.hpp"

#include <cmath>
#include <ctime>

namespace veyra::ui {

using hui::ui::Button;

namespace {
constexpr const char * kNames[kPages] = { "", "Conversation", "History", "Library", "Discover", "Downloads", "Speed", "Console", "Connect", "Log", "Options", "About" };
constexpr const char * kDash = "\xE2\x80\x93";
constexpr const char * kDot = "  \xC2\xB7  ";
constexpr double kGiB = 1073741824.0;

std::string number(bool known, const char * f, double v) { return known ? fmt(f, v) : kDash; }
float last_speed(const Live & l) {
    if (l.state == ServerState::loading || l.state == ServerState::no_model) return 0;
    if (l.state != ServerState::generating && l.answer_tps > 0) return l.answer_tps;
    if (l.gen_tps > 0) return l.gen_tps;
    for (size_t i = l.gen_history.size(); i-- > 0;) if (l.gen_history[i] > 0) return l.gen_history[i];
    return 0;
}
// A prompt that is long enough to say how far it is read.
bool reading_long(const Live & l) { return l.state == ServerState::generating && l.reading_of >= 1500; }
float share_read(const Live & l) { return (float) std::min(l.reading, l.reading_of) / (float) l.reading_of; }
std::string time_left(const Live & l) {
    if (l.reading_left < 0) return {};
    return l.reading_left >= 90 ? fmt("about %.0f min left", std::ceil(l.reading_left / 60)) : fmt("about %.0f s left", std::ceil(l.reading_left));
}
struct Span { float peak = 0, mean = 0; int n = 0; };
Span span_of(const std::vector<float> & v) {
    Span s;
    for (float x : v) if (x > 0) s.peak = std::max(s.peak, x), s.mean += x, s.n++;
    if (s.n) s.mean /= (float) s.n;
    return s;
}
// A model's name in lines that end after a - _ or . where they can.
std::vector<std::string> name_lines(const FontRef & f, const std::string & s, float size, float width, size_t most) {
    std::vector<std::string> out(1);
    for (size_t at = 0; at < s.size();) {
        size_t end = s.find_first_of("-_. ", at);
        end = end == std::string::npos ? s.size() : end + 1;
        const std::string part = s.substr(at, end - at);
        if (!out.back().empty() && f.measure(out.back() + part, size) > width) out.emplace_back();
        out.back() += part, at = end;
    }
    if (out.size() > most) {
        for (size_t i = most; i < out.size(); i++) out[most - 1] += out[i];
        out.resize(most);
    }
    for (auto & o : out) if (f.measure(o, size) > width) o = f.font->fit(o, size, width);
    return out;
}
std::string ago(long long when) {
    const long long s = (long long) std::time(nullptr) - when;
    if (s < 60) return "just now";
    if (s < 3600) return fmt("%lld min ago", s / 60);
    if (s < 86400) return fmt("%lld h ago", s / 3600);
    char t[32];
    const time_t w = (time_t) when;
    std::strftime(t, sizeof(t), "%d %b %Y", std::localtime(&w));
    return *t == '0' ? t + 1 : t;
}
std::string download_line(const Download & d) {
    const std::string size = fmt("%.1f of %.1f GiB", (double) d.done / kGiB, (double) d.bytes / kGiB);
    if (d.state == DownloadState::running && d.mbps > 0.05)
        return size + kDot + fmt("%.1f MB/s", d.mbps) + kDot + duration((double) (d.bytes - std::min(d.done, d.bytes)) / (d.mbps * 1e6)) + " left";
    if (d.state == DownloadState::running) return size + kDot + "starting";
    if (d.state == DownloadState::done) return d.note;
    if (!d.note.empty()) return size + kDot + d.note;
    return d.state == DownloadState::queued ? size + kDot + "waiting its turn" : size;
}
}  // namespace

// ---- shared pieces --------------------------------------------------------------------------------------------------

void Ui::chart(DrawList & l, const std::vector<float> & v, const Rect & g, float top, Color c) const {
    for (int i = 0; i < 3; i++) l.rounded_rect({ g.x, g.y + g.h * (float) i / 2 - 1, g.w, 1.5f }, 0, kEdge.with_alpha(i == 2 ? 1 : 0.55f));
    if (v.size() < 2 || top <= 0) return;
    const float step = g.w / 119, base = g.y + g.h;
    float px = 0, py = 0;
    for (size_t i = 0; i < v.size(); i++) {
        const float x = g.x + g.w - (float) (v.size() - 1 - i) * step, y = base - std::clamp(v[i] / top, 0.0f, 1.0f) * g.h;
        if (y < base - 1) l.gradient_rect({ x - step / 2, y, step + 0.5f, base - y }, 0, c.with_alpha(0.20f), c.with_alpha(0));
        if (i) l.line(px, py, x, y, 3, c);
        px = x, py = y;
    }
    l.circle(px, py, 6, c), l.circle(px, py, 2.5f, kObsidian);
}

void Ui::bars(DrawList & l, const std::vector<float> & v, const Rect & g, Color c) const {
    constexpr int kBars = 30;
    const float step = g.w / kBars;
    for (int i = 0; i < kBars; i++) {
        float sum = 0;
        int   n = 0;
        for (int k = 0; k < 4; k++) {  // four seconds a bar, the newest on the right
            const int at = (int) v.size() - (kBars - i) * 4 + k;
            if (at >= 0) sum += v[(size_t) at], n++;
        }
        const float h = std::max(4.0f, (n ? sum / (float) n : 0) * g.h);
        l.rounded_rect({ g.x + (float) i * step, g.y + g.h - h, step - 4, h }, 2, n && sum > 0.04f ? c.with_alpha(0.45f + 0.55f * (float) i / kBars) : kEdge);
    }
}

void Ui::figure(DrawList & l, const Rect & r, const char * name, const std::string & value, const char * unit, const std::string & note) const {
    label(l, f_, name, r.x, r.y + 22);
    const float w = text(l, f_.semibold, value, r.x, r.y + 72, 42, value == kDash ? kFaint : kInk);
    if (value != kDash) text(l, f_.regular, unit, r.x + w + 10, r.y + 72, 22, kMuted);
    line_of(l, f_.regular, note, r.x, r.y + 106, 20, r.w - 12, kFaint);
}

void Ui::empty(DrawList & l, Icon i, const char * title, const char * body) const {
    const float cx = kContentX + kContentW / 2;
    icon(l, i, cx - 38, 420, 76, kEdge);
    text(l, f_.semibold, title, cx, 556, 32, kInk, Align::center);
    text(l, f_.regular, body, cx, 598, 24, kMuted, Align::center);
}

void Ui::pill(DrawList & l, float right, float y, const std::string & s, Color c) const {
    const float w = f_.semibold.measure(s, 20) + 28;
    l.rounded_rect({ right - w, y, w, 34 }, 17, c.with_alpha(0.14f));
    text(l, f_.semibold, s, right - w / 2, y + 24, 20, c, Align::center);
}

// ---- the frame around the pages -------------------------------------------------------------------------------------

void Ui::draw_rail(DrawList & l) const {
    if (!startup_.running()) {  // the startup's own logo lands here
        logo(l, kRailX + 8, 71 - 28 * kLogoH / kLogoW, 56, kIndigo, kIndigo);
        wordmark(l, kRailX + 84, 60, 21, kInk);
    }
    for (int i = 0; i < kSectionCount; i++) {
        const bool on = i == section_of(page_);
        const Rect r{ kRailX, 164 + 64.0f * (float) i, kRailW, 56 };
        if (on) l.rounded_rect(r, kRadius, rail_ ? kIndigo.with_alpha(0.22f) : kRaised);
        icon(l, kSections[i].icon, r.x + 20, r.y + 14, 28, on ? kIndigoHi : kFaint);
        text(l, on ? f_.semibold : f_.regular, kSections[i].name, r.x + 68, r.y + 37, 25, on ? kInk : kMuted);
        // What goes on elsewhere, while another page is open.
        const bool work = (i == section_of(Page::chat) && chat_.busy) || (i == section_of(Page::downloads) && std::any_of(market_.downloads.begin(), market_.downloads.end(), [](const Download & d) { return d.state == DownloadState::running; }));
        if (work) l.circle(r.x + r.w - 26, r.cy(), 5, kIndigo);
    }
    if (!live_.newer.empty()) {
        text(l, f_.semibold, "Version " + live_.newer + " is out", kRailX + 20, 1010, 21, kIndigoHi);
        text(l, f_.regular, "Settings, About says where", kRailX + 20, 1040, 19, kFaint);
    }
}

void Ui::draw_header(DrawList & l) const {
    const Section & sec = kSections[section_of(page_)];
    float at = kContentX + text(l, f_.display, sec.name, kContentX, 90, 46, kInk) + 48;
    for (int i = sec.first; sec.pages > 1 && i < sec.first + sec.pages; i++) {  // its pages
        const bool on = i == (int) page_;
        const float w = text(l, on ? f_.semibold : f_.regular, kNames[i], at, 87, 24, on ? kInk : kFaint);
        if (on) l.rounded_rect({ at, 102, w, 4 }, 2, kIndigo);
        at += w + 34;
    }
    static constexpr const char * words[] = { "Loading", "Ready", "Writing", "Stopped", "No model loaded" };
    const Color c = live_.state == ServerState::ready ? kGood : live_.state == ServerState::generating ? kIndigo : live_.state == ServerState::failed ? kBad : live_.state == ServerState::loading ? kWarn : kFaint;
    std::string s = reading_long(live_) ? "Reading" + fmt(" %.0f%%", 100 * share_read(live_)) : words[(int) live_.state];
    if (live_.state == ServerState::loading && live_.kernels) s = "Preparing" + fmt(" %.0f%%", 100.0f * live_.kernels_made / live_.kernels);
    else if (live_.state == ServerState::loading && live_.load_progress >= 0) s += fmt(" %.0f%%", live_.load_progress * 100);
    if (!live_.model_label.empty()) s = f_.regular.font->fit(live_.model_label, 22, 420) + kDot + s;
    const float w = text(l, f_.regular, s, kContentX + kContentW, 82, 22, kMuted, Align::right);
    const float beat = live_.state == ServerState::generating && !settings_.reduced_motion ? 0.6f + 0.4f * std::sin(clock_ * 5) : 1;
    l.circle(kContentX + kContentW - w - 20, 75, 6, c.with_alpha(beat));
}

void Ui::draw_hints(DrawList & l) const {
    using B = Button;
    std::vector<hui::ui::Hint> h;
    const int id = focus();
    if (rail_) h = { { B::cross, "Open" } };
    else switch (page_) {
        case Page::home: h = { { B::cross, id == kHomeChat ? "New chat" : "Open" } }; break;
        case Page::chat:
            if (live_.state == ServerState::no_model) h = { { B::cross, "Choose a model" } };
            else if (chat_.busy) h = { { B::square, "Stop" }, { B::right_stick, "Scroll" } };
            else {
                if (serving()) h = { { B::cross, "Write" } };
                if (!chat_.messages.empty()) h.push_back({ B::triangle, "New chat" }), h.push_back({ B::right_stick, "Scroll" });
            }
            break;
        case Page::history: h = { { B::cross, "Open" }, { B::square, "Delete" } }; break;
        case Page::library: {
            const ModelRow * m = model(id);
            h = { { B::cross, m && m->current ? "Unload" : m && m->whole ? "Take apart" : "Load" } };
            if (m && m->own && !m->current) h.push_back({ B::square, "Delete" });
            break;
        }
        case Page::discover:
            if (id >= kFile) h = { { B::cross, "Download" }, { B::circle, "Back to models" } };
            else h = { { B::cross, id < kRow ? "Search" : "Files" }, { B::triangle, "Search" } };
            break;
        case Page::downloads:
            if (const int i = id - kRow; i >= 0 && i < (int) market_.downloads.size()) {
                const DownloadState s = market_.downloads[(size_t) i].state;
                if (s != DownloadState::done) h.push_back({ B::cross, s == DownloadState::paused || s == DownloadState::failed ? "Resume" : "Pause" });
                h.push_back({ B::square, s == DownloadState::done ? "Remove from the list" : "Cancel" });
            }
            break;
        case Page::connect: if (id == 2) h = { { B::cross, key_shown_ ? "Hide the key" : "Show the key" } }; break;
        case Page::log: h = { id == 4 ? hui::ui::Hint{ B::right_stick, "Scroll" } : hui::ui::Hint{ B::cross, id == 1 ? "Create" : "Change" } }; break;
        case Page::settings: h = { { B::cross, "Change" } }; break;
        case Page::about: h = { { B::cross, id == 1 ? "Show the code" : "Play" } }; break;
        default: break;
    }
    if (!rail_ && !(page_ == Page::discover && id >= kFile)) h.push_back({ B::circle, "Menu" });  // back to the models there
    if (kSections[section_of(page_)].pages > 1) h.push_back({ B::l2, "Tab", B::r2 });
    h.push_back({ B::l1, "Page", B::r1 });
    hui::ui::GlyphStyle st = hui::ui::GlyphStyle::mono(kInk, kRaised);
    st.edge = kEdge, st.label = kMuted;
    hui::ui::HintLayout at;
    at.size = 34, at.text_size = 22, at.cy = 1030, at.item_gap = 34;
    hui::ui::draw_hints(l, f_, st, h.data(), (int) h.size(), kContentX + kContentW, true, at);
}

// ---- home -----------------------------------------------------------------------------------------------------------

void Ui::draw_home(DrawList & l) const {
    const float x = kContentX, y = kContentY;
    const Live & L = live_;
    {   // Speed.
        const Rect r{ x, y, 960, 424 };
        panel(l, r);
        label(l, f_, reading_long(L) ? "Reading" : "Speed", r.x + 32, r.y + 48);
        const float now = last_speed(L);
        const bool reading = reading_long(L);
        const float w = text(l, f_.display, reading ? fmt("%.0f%%", 100 * share_read(L)) : number(now > 0, "%.1f", now), r.x + 32, r.y + 130, 80, reading || now > 0 ? kInk : kFaint);
        if (reading) text(l, f_.regular, "of " + with_commas(L.reading_of) + " tokens read", r.x + 48 + w, r.y + 130, 24, kMuted);
        else if (now > 0) text(l, f_.regular, "tokens per second", r.x + 48 + w, r.y + 130, 24, kMuted);
        const Span s = span_of(L.gen_history);
        const std::string state = reading ? time_left(L) : L.state == ServerState::generating ? "Writing now" : L.state == ServerState::loading ? L.kernels ? "Preparing the first start" : "Loading the model" : L.state == ServerState::no_model ? "No model loaded" : L.state == ServerState::failed ? "The engine stopped. Its log is under System." : s.n ? "Last answer" : "Waiting for the first question";
        text(l, f_.regular, state, r.x + r.w - 32, r.y + 50, 22, kMuted, Align::right);
        if (L.state == ServerState::loading && L.kernels) {
            bar(l, { r.x + 32, r.y + 236, r.w - 64, 14 }, (float) L.kernels_made / L.kernels, kIndigo);
            text(l, f_.regular, fmt("%u of %u programs for the GPU are ready. ", (unsigned) L.kernels_made, (unsigned) L.kernels) + "This takes about half a minute, once.", r.x + 32, r.y + 290, 22, kMuted);
        } else if (L.state == ServerState::loading) {
            const float p = std::max(0.0f, L.load_progress);
            bar(l, { r.x + 32, r.y + 236, r.w - 64, 14 }, p, kIndigo);
            text(l, f_.regular, fmt("%.1f of about %.1f GiB in memory", p * L.load_gib, L.load_gib), r.x + 32, r.y + 290, 22, kMuted);
        } else if (reading) {
            bar(l, { r.x + 32, r.y + 236, r.w - 64, 14 }, share_read(L), kIndigo);
            text(l, f_.regular, "The answer starts once everything is read.", r.x + 32, r.y + 290, 22, kMuted);
        } else {
            chart(l, L.gen_history, { r.x + 32, r.y + 176, r.w - 64, 196 }, s.peak * 1.15f, kIndigo);
            text(l, f_.regular, "2 min ago", r.x + 32, r.y + 402, 20, kFaint);
            text(l, f_.regular, "now", r.x + r.w - 32, r.y + 402, 20, kFaint, Align::right);
        }
    }
    {   // Memory.
        const Rect r{ x + 980, y, 488, 202 };
        panel(l, r);
        label(l, f_, "Memory", r.x + 28, r.y + 46);
        const double used = L.pool_gib - L.free_gib;
        const float w = text(l, f_.semibold, number(L.pool_gib > 0, "%.1f", used), r.x + 28, r.y + 112, 48, kInk);
        if (L.pool_gib > 0) text(l, f_.regular, fmt("of %.1f GiB", L.pool_gib), r.x + 40 + w, r.y + 112, 22, kMuted);
        bar(l, { r.x + 28, r.y + 146, r.w - 56, 12 }, L.pool_gib > 0 ? (float) (used / L.pool_gib) : 0, kIndigo);
    }
    {   // Load.
        const Rect r{ x + 980, y + 222, 488, 202 };
        panel(l, r);
        label(l, f_, "GPU", r.x + 28, r.y + 46);
        text(l, f_.semibold, fmt("%.0f%%", L.gpu_busy * 100), r.x + 28, r.y + 112, 48, kInk);
        const bool warm = L.soc_temp > -100;
        text(l, f_.regular, warm ? fmt("%.0f \xC2\xB0""C", L.soc_temp) + (L.soc_power_w > 0 ? fmt("%s%.0f W", kDot, L.soc_power_w) : "") : "", r.x + 28, r.y + 160, 22, kMuted);
        bars(l, L.gpu_history, { r.x + 210, r.y + 40, 250, 124 }, kIndigo);
    }
    {   // Chats.
        const Rect r{ x, y + 444, 470, 92 };
        l.rounded_rect(r, kRadius, kIndigo);
        icon(l, Icon::chat, r.x + 28, r.y + 28, 36, kObsidian);
        text(l, f_.semibold, "New chat", r.x + 84, r.y + 56, 28, kObsidian);
        for (int i = 0; i < 3; i++) {
            const Rect c{ x, y + 548 + 97.0f * (float) i, 470, 85 };
            panel(l, c);
            if (i >= (int) chat_.history.size()) {
                if (i == 0) text(l, f_.regular, "Your conversations show up here.", c.x + 28, c.y + 51, 22, kFaint);
                continue;
            }
            const ChatHead & h = chat_.history[(size_t) i];
            line_of(l, f_.semibold, h.title, c.x + 28, c.y + 38, 23, c.w - 56, kInk);
            text(l, f_.regular, ago(h.when), c.x + 28, c.y + 66, 20, kFaint);
        }
    }
    {   // The model.
        const Rect r{ x + 490, y + 444, 470, 382 };
        panel(l, r);
        label(l, f_, "Model", r.x + 28, r.y + 46);
        if (L.model_label.empty()) {
            text(l, f_.semibold, "None loaded", r.x + 28, r.y + 96, 30, kInk);
            text(l, f_.regular, L.models.empty() ? "Get one under Models." : fmt("%zu in the library", L.models.size()), r.x + 28, r.y + 134, 22, kMuted);
        } else {
            float at = r.y + 94;
            for (const auto & s : name_lines(f_.semibold, L.model_label, 28, r.w - 56, 2)) text(l, f_.semibold, s, r.x + 28, at, 28, kInk), at += 36;
            // How full its context is. From 80 % on, chats are summed up.
            const float used = L.ctx ? std::min(1.0f, (float) L.ctx_used / (float) L.ctx) : 0, cx = r.x + 98, cy = r.y + 236;
            l.ring(cx, cy, 70, 13, kEdge);
            if (used > 0) l.arc(cx, cy, 70, 13, 0, std::max(0.02f, 6.2832f * used), used >= 0.8f ? kWarn : kIndigo);
            text(l, f_.semibold, !L.ctx ? kDash : used > 0 && used < 0.01f ? "<1%" : fmt("%.0f%%", 100 * used), cx, cy + 11, 31, kInk, Align::center);
            text(l, f_.regular, "Context used", cx + 98, cy - 32, 22, kMuted);
            text(l, f_.semibold, L.ctx ? with_commas(L.ctx_used) : kDash, cx + 98, cy + 9, 32, kInk);
            if (L.ctx) text(l, f_.regular, "of " + with_commas(L.ctx) + " tokens", cx + 98, cy + 44, 22, kMuted);
            line_of(l, f_.regular, (L.engine.empty() ? "" : L.engine + kDot) + with_commas(L.tokens) + " tokens written", r.x + 28, r.y + 352, 21, r.w - 56, kFaint);
        }
    }
    {   // Connect.
        const Rect r{ x + 980, y + 444, 488, 382 };
        panel(l, r);
        label(l, f_, "On your computer", r.x + 28, r.y + 46);
        text(l, f_.semibold, L.address.empty() ? "No network" : L.address, r.x + 28, r.y + 94, 30, kInk);
        float at = r.y + 144;
        for (const auto & s : f_.regular.font->wrap("Use this console's model from Claude Code, or from any app that speaks the OpenAI or Anthropic API.", 22, r.w - 56)) text(l, f_.regular, s, r.x + 28, at, 22, kMuted), at += 32;
        const Rect c{ r.x + 28, r.y + 282, r.w - 56, 62 };
        l.rounded_rect(c, 10, kObsidian);
        text(l, f_.mono, "veyra claude", c.x + 20, c.y + 39, 22, kIndigoHi);
    }
}

// ---- chat -----------------------------------------------------------------------------------------------------------

constexpr float kTextSize = 25, kLineH = 37, kCodeH = 32, kBubble = 980, kSummedH = 56;

const Ui::Laid & Ui::laid(size_t i) const {
    if (laid_for_ != chat_.id || laid_.size() > chat_.messages.size()) laid_.clear(), laid_for_ = chat_.id;
    if (laid_.size() < chat_.messages.size()) laid_.resize(chat_.messages.size());
    const ChatMessage & m = chat_.messages[i];
    Laid & d = laid_[i];
    const size_t size = m.text.size() + m.thinking.size() + m.error.size() + 1;
    if (d.size == size && d.done == m.done) return d;
    d = {}, d.size = size, d.done = m.done;
    const bool user = m.role == "user";
    const float width = user ? kBubble - 64 : kContentW - 60;
    const auto add = [&](Line::Kind k, const std::string & s, float size_px, const FontRef & f) {
        for (auto & w : f.font->wrap(s, size_px, width - (k == Line::code ? 48 : 0))) d.lines.push_back({ k, std::move(w) });
    };
    if (!m.thinking.empty() && m.text.empty() && !m.done) {  // the end of what it thinks, while it thinks
        add(Line::quiet, m.thinking.size() > 700 ? m.thinking.substr(m.thinking.size() - 700) : m.thinking, 22, f_.regular);
        if (d.lines.size() > 4) d.lines.erase(d.lines.begin(), d.lines.end() - 4);
    }
    bool code = false;
    for (size_t at = 0; at < m.text.size();) {
        size_t end = m.text.find('\n', at);
        if (end == std::string::npos) end = m.text.size();
        std::string s = m.text.substr(at, end - at);
        at = end + 1;
        for (size_t t; (t = s.find('\t')) != std::string::npos;) s.replace(t, 1, "    ");
        if (!user && s.rfind("```", s.find_first_not_of(' ')) != std::string::npos && s.find("```") == s.find_first_not_of(' ')) { code = !code; continue; }
        if (code) {  // wrap() drops the spaces a line starts with
            const std::string pad(std::min(s.find_first_not_of(' '), s.size()), ' ');
            if (pad.size() == s.size()) { d.lines.push_back({ Line::code, "" }); continue; }
            for (auto & w : f_.mono.font->wrap(s.substr(pad.size()), 21, std::max(200.0f, width - 48 - f_.mono.measure(pad, 21)))) d.lines.push_back({ Line::code, pad + w });
            continue;
        }
        if (s.find_first_not_of(' ') == std::string::npos) { if (!d.lines.empty() && d.lines.back().kind != Line::gap) d.lines.push_back({ Line::gap, "" }); continue; }
        Line::Kind k = Line::text;
        if (!user) {
            const size_t hash = s.find_first_not_of('#');
            if (hash && hash != std::string::npos && hash < 7 && s[hash] == ' ') s.erase(0, hash + 1), k = Line::head;
            for (size_t p; (p = s.find("**")) != std::string::npos;) s.erase(p, 2);
            s.erase(std::remove(s.begin(), s.end(), '`'), s.end());
            const size_t dash = s.find_first_not_of(' ');
            if (dash != std::string::npos && (s[dash] == '-' || s[dash] == '*') && dash + 1 < s.size() && s[dash + 1] == ' ') s.replace(dash, 1, "\xE2\x80\xA2");
        }
        add(k, s, k == Line::head ? 28 : kTextSize, k == Line::head ? f_.semibold : f_.regular);
    }
    while (!d.lines.empty() && d.lines.back().kind == Line::gap) d.lines.pop_back();
    if (!m.error.empty()) add(Line::quiet, m.error, 22, f_.regular);
    for (const Line & n : d.lines) d.h += n.kind == Line::code || n.kind == Line::quiet ? kCodeH : n.kind == Line::gap ? 16 : n.kind == Line::head ? 46 : kLineH;
    return d;
}

float Ui::chat_height() const {
    float h = 0;
    for (size_t i = 0; i < chat_.messages.size(); i++) h += laid(i).h + (chat_.messages[i].role == "user" ? 68 : 84);
    return h + (chat_.summed_up ? kSummedH : 0);
}

void Ui::draw_chat(DrawList & l) const {
    const Rect v = view(), box{ kContentX, 908, kContentW, 76 };
    const bool none = live_.state == ServerState::no_model;
    if (chat_.messages.empty()) {
        if (none) empty(l, Icon::models, "No model is loaded", "Choose one first. Then you can chat here.");
        else {
            logo(l, v.x + v.w / 2 - 60, 400, 120, kIndigo, kIndigo);
            text(l, f_.semibold, live_.state == ServerState::loading ? "The model is loading" : "What is on your mind?", v.x + v.w / 2, 556, 34, kInk, Align::center);
            text(l, f_.regular, "Everything stays on this console.", v.x + v.w / 2, 600, 24, kMuted, Align::center);
        }
    } else {
        l.push_clip({ v.x - 8, v.y - 8, v.w + 16, v.h + 8 });
        const float all = chat_height();
        float y = (all < v.h ? v.y : v.y + v.h - all) + scroll_[(size_t) page_].offset();
        const auto summed_up_line = [&](float top) {  // what is above it, the model knows as a summary
            const char * say = "Summed up for the model, to make room";
            const float w = f_.regular.measure(say, 20), mid = v.x + v.w / 2;
            text(l, f_.regular, say, mid, top + 26, 20, kFaint, Align::center);
            l.rounded_rect({ v.x + 4, top + 19, (v.w - w) / 2 - 32, 1.5f }, 0, kEdge), l.rounded_rect({ mid + w / 2 + 24, top + 19, (v.w - w) / 2 - 40, 1.5f }, 0, kEdge);
        };
        for (size_t i = 0; i < chat_.messages.size(); i++) {
            const ChatMessage & m = chat_.messages[i];
            const Laid & d = laid(i);
            const bool  user = m.role == "user";
            const float h = d.h + (user ? 68 : 84);
            if (chat_.summed_up && (int) i == chat_.summed_up) summed_up_line(y), y += kSummedH;
            if (y + h > v.y - 20 && y < v.y + v.h) {
                float at = y + (user ? 20 : 40), x = v.x + 4;
                if (user) {
                    float w = 0;
                    for (const Line & n : d.lines) w = std::max(w, f_.regular.measure(n.s, kTextSize));
                    x = v.x + v.w - w - 48;
                    l.rounded_rect({ x - 30, y, w + 60, d.h + 40 }, kRadius, kRaised);
                } else {
                    logo(l, v.x + 4, y + 8, 28, kIndigo, kIndigo);
                    std::string note;
                    if (!m.done) {
                        note = chat_.compacting ? "Making room" : !m.text.empty() ? "Writing" : !m.thinking.empty() ? "Thinking" : "Reading";
                        if (note == "Reading" && reading_long(live_)) note += fmt(" %.0f%%", 100 * share_read(live_)) + (live_.reading_left < 0 ? "" : kDot + time_left(live_));
                    }
                    else {
                        if (m.tokens) note = with_commas((unsigned) m.tokens) + " tokens";
                        if (m.tps > 0) note += std::string(kDot) + fmt("%.0f per second", m.tps);
                        if (!m.thinking.empty()) note += (note.empty() ? "" : kDot) + std::string("thought first");
                    }
                    text(l, f_.regular, note, v.x + 46, y + 25, 20, kFaint);
                    if (!m.done && !settings_.reduced_motion) {
                        const float nx = v.x + 46 + f_.regular.measure(note, 20) + 12;
                        for (int k = 0; k < 3; k++) l.circle(nx + 10.0f * (float) k, y + 19, 3, kIndigo.with_alpha(0.35f + 0.65f * std::max(0.0f, std::sin(clock_ * 6 - (float) k * 0.9f))));
                    }
                }
                for (size_t k = 0; k < d.lines.size(); k++) {
                    const Line & n = d.lines[k];
                    const bool shown = at > v.y - 50 && at < v.y + v.h + 10;
                    const bool err = n.kind == Line::quiet && m.done;
                    switch (n.kind) {
                        case Line::code:
                            if (shown) l.rounded_rect({ x, at, v.w - 60, kCodeH + 0.5f }, 0, kPanel), l.rounded_rect({ x, at, 3, kCodeH + 0.5f }, 0, kIndigoLo), text(l, f_.mono, n.s, x + 24, at + 23, 21, kIndigoHi);
                            at += kCodeH;
                            break;
                        case Line::quiet: if (shown) text(l, f_.regular, n.s, x, at + 24, 22, err ? kBad : kFaint); at += kCodeH; break;
                        case Line::head: if (shown) text(l, f_.semibold, n.s, x, at + 34, 28, kInk); at += 46; break;
                        case Line::gap: at += 16; break;
                        case Line::text: if (shown) text(l, f_.regular, n.s, x, at + 27, kTextSize, kInk); at += kLineH; break;
                    }
                }
            }
            y += h;
        }
        if (chat_.summed_up && chat_.summed_up == (int) chat_.messages.size()) summed_up_line(y);
        l.pop_clip();
        if (all > v.h) {  // where in the conversation this is
            const float k = v.h / all, up = scroll_[(size_t) page_].offset() / all;
            l.rounded_rect({ v.x + v.w - 5, v.y + v.h * (1 - k - up), 5, v.h * k }, 2.5f, kEdge);
        }
    }
    panel(l, box);
    const bool draft = !keys_.search && !keys_.text.empty();
    line_of(l, f_.regular, none ? "Load a model to chat" : chat_.compacting ? "Summing up the conversation to make room" : chat_.busy ? "Answering" : draft ? keys_.text : "Write a message", box.x + 28, box.y + 47, 25, box.w - 420, draft && !chat_.busy ? kInk : kFaint);
    if (live_.ctx && !none) text(l, f_.regular, with_commas(live_.ctx_used) + " of " + with_commas(live_.ctx) + " tokens in use", box.x + box.w - 28, box.y + 46, 20, kFaint, Align::right);
}

void Ui::draw_history(DrawList & l) const {
    if (chat_.history.empty()) return empty(l, Icon::history, "No conversations yet", "What you ask on the Chat page is kept here, on this console.");
    for (size_t i = 0; i < chat_.history.size(); i++) {
        const Rect r{ kContentX, kContentY + 100.0f * (float) i, kContentW, 88 };
        const float at = r.y - scroll_[(size_t) page_].offset();
        if (at > 1000 || at < 40) continue;
        const ChatHead & h = chat_.history[i];
        panel(l, r);
        line_of(l, f_.semibold, h.title, r.x + 28, r.y + 40, 25, r.w - 330, kInk);
        text(l, f_.regular, fmt("%d %s", h.messages, h.messages == 1 ? "message" : "messages"), r.x + 28, r.y + 69, 20, kFaint);
        text(l, f_.regular, ago(h.when), r.x + r.w - 28, r.y + 53, 22, kMuted, Align::right);
    }
}

// ---- models ---------------------------------------------------------------------------------------------------------

void Ui::draw_library(DrawList & l) const {
    if (live_.models.empty()) return empty(l, Icon::models, "The library is empty", "Get a model under Discover, or copy one to /data/veyra/models over FTP.");
    for (size_t i = 0; i < live_.models.size(); i++) {
        const ModelRow & m = live_.models[i];
        const Rect r{ kContentX, kContentY + 108.0f * (float) i, 956, 96 };
        const float at = r.y - scroll_[(size_t) page_].offset();
        if (at > 1000 || at < 20) continue;
        panel(l, r);
        if (m.current) l.rounded_rect({ r.x, r.y + 22, 4, r.h - 44 }, 2, kIndigo);
        const float dim = m.fits || m.current || m.whole ? 1 : 0.55f;
        line_of(l, f_.semibold, m.label, r.x + 28, r.y + 42, 25, r.w - 240, kInk.with_alpha(dim));
        std::string line = m.size_gib > 0 ? fmt("%.1f GiB", m.size_gib) + kDot + m.drive : m.drive;
        if (m.veyra) line += std::string(kDot) + "Veyra engine";
        if (m.speed > 0) line += kDot + fmt("about %.0f tokens/s", m.speed);
        line_of(l, f_.regular, line, r.x + 28, r.y + 73, 21, r.w - 240, kMuted.with_alpha(dim));
        pill(l, r.x + r.w - 28, r.cy() - 17, m.current ? "In use" : m.fits ? "Fits" : m.whole ? "In one file" : m.arch.empty() ? "Unreadable" : "Too big",
             m.current ? kIndigoHi : m.fits ? kGood : m.whole ? kMuted : kWarn);
    }
}

void Ui::draw_discover(DrawList & l) const {
    if (market_.repos.empty()) {
        if (market_.busy) return spinner(l, kContentX + kContentW / 2, 560, 34, clock_);
        return empty(l, Icon::search, "Nothing found", market_.status.empty() ? "Try another word." : market_.status.c_str());
    }
    const float top = view().y, off = scroll_[(size_t) page_].offset();
    if (!in_files_) {
        for (size_t i = 0; i < market_.repos.size(); i++) {
            const Rect r{ kContentX, top + 88.0f * (float) i, kContentW, 76 };
            if (r.y - off > 1000 || r.y - off < 100) continue;
            const MarketRepo & m = market_.repos[i];
            panel(l, r);
            line_of(l, f_.semibold, m.id, r.x + 28, r.y + 48, 24, r.w - (m.veyra ? 560 : 360), kInk);
            if (m.downloads) text(l, f_.regular, with_commas(m.downloads) + " downloads", r.x + r.w - 28, r.y + 47, 21, kMuted, Align::right);
            if (m.veyra) pill(l, r.x + r.w - 290, r.cy() - 17, "Veyra engine", kIndigoHi);
        }
        return;
    }
    if (market_.open < 0 || market_.open >= (int) market_.repos.size() || market_.repos[(size_t) market_.open].files.empty()) {
        if (market_.busy) return spinner(l, kContentX + kContentW / 2, 560, 34, clock_);
        return empty(l, Icon::models, "No files", market_.status.empty() ? "This repository has no GGUF files that can be used." : market_.status.c_str());
    }
    const auto & files = market_.repos[(size_t) market_.open].files;
    for (size_t i = 0; i < files.size(); i++) {
        const Rect r{ kContentX, top + 96.0f * (float) i, kContentW, 84 };
        if (r.y - off > 1000 || r.y - off < 160) continue;
        const MarketFile & m = files[i];
        panel(l, r);
        line_of(l, f_.semibold, m.title(), r.x + 28, r.y + 37, 23, r.w - 300, kInk.with_alpha(m.fits == 0 ? 0.55f : 1));
        std::string line = fmt("%.1f GiB", (double) m.all_bytes() / kGiB);
        if (m.speed > 0) line += kDot + fmt("about %.0f tokens/s", m.speed);
        if (!m.plan.empty()) line += kDot + m.plan.substr(0, m.plan.find(". "));  // the whole story is told in the library
        line_of(l, f_.regular, line, r.x + 28, r.y + 66, 20, r.w - 300, kMuted);
        if (m.checking) spinner(l, r.x + r.w - 46, r.cy(), 14, clock_);
        else if (m.best && m.fits != 0) pill(l, r.x + r.w - 28, r.cy() - 17, "Recommended", kIndigoHi);
        else if (m.fits != -1) pill(l, r.x + r.w - 28, r.cy() - 17, m.fits == 1 ? "Fits" : m.fits == 0 ? "Too big" : "Unknown", m.fits == 1 ? kGood : m.fits == 0 ? kWarn : kFaint);
    }
}

void Ui::draw_downloads(DrawList & l) const {
    if (market_.downloads.empty()) return empty(l, Icon::download, "No downloads", "Choose a model under Discover.");
    for (size_t i = 0; i < market_.downloads.size(); i++) {
        const Download & d = market_.downloads[i];
        const Rect r{ kContentX, kContentY + 132.0f * (float) i, kContentW, 120 };
        const float at = r.y - scroll_[(size_t) page_].offset();
        if (at > 1000 || at < 90) continue;
        panel(l, r);
        static constexpr const char * words[] = { "Waiting", "Downloading", "Trying again", "Paused", "Failed", "Done" };
        const Color c = d.state == DownloadState::running ? kIndigoHi : d.state == DownloadState::done ? kGood : d.state == DownloadState::failed ? kBad : d.state == DownloadState::retrying ? kWarn : kMuted;
        line_of(l, f_.semibold, d.name(), r.x + 28, r.y + 40, 24, r.w - 260, kInk);
        pill(l, r.x + r.w - 28, r.y + 18, d.state == DownloadState::running && d.repo.empty() ? "Taking apart" : words[(int) d.state], c);
        bar(l, { r.x + 28, r.y + 60, r.w - 56, 8 }, d.bytes ? (float) ((double) d.done / (double) d.bytes) : 0, d.state == DownloadState::done ? kGood : d.state == DownloadState::failed ? kBad : kIndigo);
        line_of(l, f_.regular, download_line(d), r.x + 28, r.y + 98, 20, r.w - 56, kMuted);
    }
}

// ---- measurements ---------------------------------------------------------------------------------------------------

void Ui::draw_speed(DrawList & l) const {
    const float x = kContentX, y = kContentY, w = kContentW;
    const Live & L = live_;
    const Span s = span_of(L.gen_history);
    {
        const Rect r{ x, y, w, 360 };
        panel(l, r);
        label(l, f_, "Tokens per second", r.x + 32, r.y + 48);
        const float now = last_speed(L);
        text(l, f_.display, number(now > 0, "%.1f", now), r.x + 32, r.y + 124, 72, now > 0 ? kInk : kFaint);
        float at = r.y + 192;
        for (const auto & [k, v] : { std::pair<const char *, float>{ "Fastest second", s.peak }, { "Average while writing", s.mean } })
            text(l, f_.regular, k, r.x + 32, at, 21, kMuted), text(l, f_.semibold, number(v > 0, "%.1f", v), r.x + 32, at + 36, 28, kInk), at += 84;
        chart(l, L.gen_history, { r.x + 330, r.y + 44, r.w - 372, 250 }, s.peak * 1.15f, kIndigo);
        text(l, f_.regular, "2 min ago", r.x + 330, r.y + 328, 20, kFaint);
        text(l, f_.regular, "now", r.x + r.w - 42, r.y + 328, 20, kFaint, Align::right);
        if (s.peak > 0) text(l, f_.regular, fmt("%.0f", s.peak * 1.15f), r.x + 318, r.y + 50, 20, kFaint, Align::right), text(l, f_.regular, "0", r.x + 318, r.y + 298, 20, kFaint, Align::right);
    }
    const auto four = [&](float top, const std::array<std::array<std::string, 4>, 4> & f) {
        const Rect r{ x, top, w, 150 };
        panel(l, r);
        for (int i = 0; i < 4; i++) figure(l, { r.x + 32 + 360.0f * (float) i, r.y + 24, 340, 0 }, f[(size_t) i][0].c_str(), f[(size_t) i][1], f[(size_t) i][2].c_str(), f[(size_t) i][3]);
    };
    four(y + 380, { { { "Reading", number(L.prompt_tps > 0, "%.0f", L.prompt_tps), "tokens/s", "The last question" },
                      { "Written", with_commas(L.tokens), "tokens", "Since the app started" },
                      { "Read", with_commas(L.prompt_tokens), "tokens", "Since the app started" },
                      { "Context in use", L.ctx ? fmt("%.0f", 100.0 * L.ctx_used / L.ctx) : kDash, "%", L.ctx ? with_commas(L.ctx_used) + " of " + with_commas(L.ctx) : "" } } });
    float at = y + 550;
    if (L.experts) {
        const double hit = L.experts_asked ? 100.0 * (1 - (double) L.experts_missed / (double) L.experts_asked) : 0;
        four(at, { { { "Drafts kept", number(L.drafts_sent > 0, "%.0f", L.drafts_sent ? 100.0 * (double) L.drafts_kept / (double) L.drafts_sent : 0), "%", with_commas(L.drafts_kept) + " of " + with_commas(L.drafts_sent) },
                     { "Experts in memory", number(true, "%.0f", 100.0 * L.experts_held / L.experts), "%", with_commas(L.experts_held) + " of " + with_commas(L.experts) },
                     { "Found in memory", number(L.experts_asked > 0, "%.1f", hit), "%", "The rest comes from the drive" },
                     { "Drive", fmt("%.0f", L.drive_mbps), "MB/s", "Experts read, last second" } } });
        at += 170;
    }
    const Rect r{ x, at, w, 286 };
    panel(l, r);
    for (int i = 0; i < 2; i++) {
        const float gx = r.x + 32 + 718.0f * (float) i;
        label(l, f_, i ? "CPU" : "GPU", gx, r.y + 46);
        text(l, f_.semibold, fmt("%.0f%%", (i ? L.cpu_use : L.gpu_busy) * 100), gx + 686, r.y + 50, 30, kInk, Align::right);
        chart(l, i ? L.cpu_history : L.gpu_history, { gx, r.y + 82, 686, 160 }, 1, i ? kGood : kIndigo);
    }
}

void Ui::draw_console(DrawList & l) const {
    const float x = kContentX, y = kContentY, w = kContentW;
    const Live & L = live_;
    {
        const Rect r{ x, y, w, 250 };
        panel(l, r);
        label(l, f_, "Memory for models", r.x + 32, r.y + 48);
        text(l, f_.regular, L.pool_gib > 0 ? fmt("%.1f of %.1f GiB free", L.free_gib, L.pool_gib) : kDash, r.x + r.w - 32, r.y + 48, 22, kMuted, Align::right);
        // Only what is known: the model and its context as planned, the app's heap as measured, the rest as "other".
        const double used = std::max(0.0, L.pool_gib - L.free_gib), kv = L.model_label.empty() ? 0 : std::min(used, L.kv_gib), heap = std::min(used - kv, L.heap_gib);
        const double rest = std::max(0.0, used - kv - heap);
        const struct { const char * name; double v; Color c; } parts[] = { { L.model_label.empty() ? "Screen and system" : "Model and engine", rest, kIndigo }, { "Context", kv, kIndigoHi }, { "App", heap, kGood }, { "Free", L.free_gib, kEdge } };
        const Rect b{ r.x + 32, r.y + 84, r.w - 64, 40 };
        float at = b.x, col = b.x;
        for (const auto & p : parts) {
            const float pw = L.pool_gib > 0 ? b.w * (float) (p.v / L.pool_gib) : 0;
            if (pw > 3) l.rounded_rect({ at, b.y, pw - 3, b.h }, 6, p.c);
            at += pw;
            l.rounded_rect({ col, r.y + 164, 14, 14 }, 4, p.c);
            text(l, f_.regular, p.name, col + 26, r.y + 178, 22, kMuted);
            text(l, f_.semibold, L.pool_gib > 0 ? fmt("%.1f GiB", p.v) : kDash, col + 26, r.y + 212, 26, kInk);
            col += 350;
        }
    }
    for (int i = 0; i < 2; i++) {
        const Rect r{ x + 744.0f * (float) i, y + 270, 724, 300 };
        panel(l, r);
        label(l, f_, i ? "Power" : "Temperature", r.x + 32, r.y + 48);
        const auto & v = i ? L.power_history : L.temp_history;
        const bool known = i ? L.soc_power_w > 0 : L.soc_temp > -100;
        text(l, f_.semibold, known ? (i ? fmt("%.0f W", L.soc_power_w) : fmt("%.0f \xC2\xB0""C", L.soc_temp)) : kDash, r.x + r.w - 32, r.y + 54, 34, known ? kInk : kFaint, Align::right);
        std::string note = i ? (L.energy_wh > 0 ? fmt("%.1f Wh since the app started", L.energy_wh) : "") : (L.cpu_temp > -100 ? fmt("CPU %.0f \xC2\xB0""C", L.cpu_temp) : "");
        if (!i && L.fan >= 0) note += (note.empty() ? "" : kDot) + fmt("fan %.0f%%", L.fan * 100);
        if (i && L.cpu_ghz > 0) note += (note.empty() ? "" : kDot) + fmt("CPU %.1f GHz", L.cpu_ghz);
        text(l, f_.regular, known ? note : "This console did not share it", r.x + 32, r.y + 86, 21, kMuted);
        if (known) chart(l, v, { r.x + 32, r.y + 118, r.w - 74, 144 }, i ? 200 : 100, i ? kGood : kIndigo);
    }
    const Rect r{ x, y + 590, w, 96 + 62.0f * (float) std::max<size_t>(1, L.drives.size()) };
    panel(l, r);
    label(l, f_, "Storage", r.x + 32, r.y + 48);
    float at = r.y + 96;
    for (const Drive & d : L.drives) {
        text(l, f_.regular, d.name, r.x + 32, at + 8, 24, kInk);
        if (d.total > 0) bar(l, { r.x + 330, at - 5, 700, 12 }, (float) (1 - d.free / d.total), kIndigo);
        text(l, f_.regular, d.total > 0 ? fmt("%.0f of %.0f GiB free", d.free, d.total) : "Space unknown", r.x + r.w - 32, at + 8, 22, kMuted, Align::right);
        at += 62;
    }
    if (L.drives.empty()) text(l, f_.regular, "Looking for drives", r.x + 32, at + 8, 22, kFaint);
}

// ---- network, diagnostics, settings, about --------------------------------------------------------------------------

void Ui::draw_connect(DrawList & l) const {
    const float x = kContentX, y = kContentY, w = kContentW;
    const bool on = serving();
    {
        const Rect r{ x, y, 724, 250 };
        panel(l, r);
        label(l, f_, "Address", r.x + 32, r.y + 48);
        text(l, f_.semibold, live_.address.empty() ? "No network" : live_.address, r.x + 32, r.y + 112, 40, kInk);
        text(l, f_.regular, live_.address.empty() ? "Connect this console to your network in its settings." : on ? "Answers on your home network" : "Answers once a model is loaded", r.x + 32, r.y + 156, 22, on ? kGood : kMuted);
        text(l, f_.regular, with_commas(live_.requests) + (live_.requests == 1 ? " request" : " requests") + " since the app started", r.x + 32, r.y + 206, 21, kFaint);
    }
    {
        const Rect r{ x + 744, y, 724, 250 };
        panel(l, r);
        label(l, f_, "Key", r.x + 32, r.y + 48);
        if (key_.empty()) {
            text(l, f_.semibold, "No key", r.x + 32, r.y + 112, 34, kInk);
            text(l, f_.regular, "Anyone on your network can use the model.", r.x + 32, r.y + 156, 22, kWarn);
        } else {
            std::string first = key_shown_ ? key_.substr(0, 32) : "", rest = key_shown_ && key_.size() > 32 ? key_.substr(32) : "";
            if (!key_shown_) for (int i = 0; i < 16; i++) first += "\xE2\x80\xA2";
            text(l, f_.mono, first, r.x + 32, r.y + 106, 30, kIndigoHi);
            if (!rest.empty()) text(l, f_.mono, rest, r.x + 32, r.y + 144, 30, kIndigoHi);
            text(l, f_.regular, key_shown_ ? "Cross hides it" : "Cross shows it", r.x + 32, r.y + 206, 21, kFaint);
        }
    }
    {
        const Rect r{ x, y + 270, w, 270 };
        panel(l, r);
        label(l, f_, "Claude Code on your computer", r.x + 32, r.y + 48);
        text(l, f_.regular, "Install Veyra on the computer and run this once. It asks for the key above and remembers this console.", r.x + 32, r.y + 92, 23, kMuted);
        const Rect c{ r.x + 32, r.y + 118, r.w - 64, 70 };
        l.rounded_rect(c, 10, kObsidian);
        text(l, f_.mono, "veyra connect " + (live_.address.empty() ? "CONSOLE:8081" : live_.address), c.x + 24, c.y + 44, 25, kIndigoHi);
        text(l, f_.regular, "After that, veyra claude opens Claude Code on this model. Your normal Claude Code stays as it is.", r.x + 32, r.y + 232, 21, kFaint);
    }
    {
        const Rect r{ x, y + 560, w, 276 };
        panel(l, r);
        label(l, f_, "Other apps", r.x + 32, r.y + 48);
        const bool own = live_.engine != "llama.cpp";
        const std::pair<const char *, const char *> rows[] = { { "OpenAI chat", "/v1/chat/completions" }, { "OpenAI responses", "/v1/responses" }, { "Anthropic messages", "/v1/messages" }, { "Health", "/health" } };
        float at = r.y + 98;
        for (const auto & [k, v] : rows) {
            text(l, f_.regular, k, r.x + 32, at, 23, kMuted), text(l, f_.mono, v, r.x + 330, at, 23, kInk), at += 44;
        }
        text(l, f_.regular, own ? "Your own apps send the key as a bearer token." : "", r.x + r.w - 32, r.y + 48, 21, kFaint, Align::right);
    }
}

void Ui::draw_log(DrawList & l) const {
    const float x = kContentX, y = kContentY;
    const auto button = [&](int i, Icon ic, const char * name, const std::string & note) {
        const Rect r{ x + 496.0f * (float) i, y, 476, 88 };
        panel(l, r);
        icon(l, ic, r.x + 26, r.y + 28, 32, kIndigo);
        text(l, f_.semibold, name, r.x + 80, r.y + 39, 23, kInk);
        line_of(l, f_.regular, note, r.x + 80, r.y + 67, 20, r.w - 100, kMuted);
    };
    button(0, Icon::download, "Debug report", debug_note_);
    button(1, Icon::diagnostics, "Log", log_engine_ ? "The engine" : "The app");
    button(2, Icon::search, "Show", log_errors_ ? "Only errors and warnings" : "Everything");
    const Rect r{ x, y + 108, kContentW, 728 };
    panel(l, r);
    const auto lines = log_view();
    if (lines.empty()) return text(l, f_.regular, log_errors_ ? "No errors or warnings." : "This log is empty.", r.x + 28, r.y + 52, 23, kMuted), void();
    const int end = std::max(0, (int) lines.size() - log_up_), from = std::max(0, end - kLogLines);
    l.push_clip({ r.x + 8, r.y + 8, r.w - 16, r.h - 16 });
    for (int i = from; i < end; i++) {
        const std::string & s = lines[(size_t) i];
        const int lv = log_level(s);
        line_of(l, f_.mono, s, r.x + 28, r.y + 40 + 28.6f * (float) (i - from), 20, r.w - 70, lv == 2 ? kBad : lv == 1 ? kWarn : kMuted);
    }
    l.pop_clip();
    if ((int) lines.size() > kLogLines) {
        const float k = (float) kLogLines / (float) lines.size(), h = r.h - 32;
        l.rounded_rect({ r.x + r.w - 14, r.y + 16 + h * (float) from / (float) lines.size(), 5, std::max(30.0f, h * k) }, 2.5f, kFaint);
    }
}

void Ui::draw_settings(DrawList & l) const {
    const auto items = layout();
    Settings now = settings_;
    for (size_t i = 0; i < items.size(); i++) {
        const SettingRow & s = setting_rows()[i];
        const Rect r = items[i].r;
        const float at = r.y - scroll_[(size_t) page_].offset();
        if (at > 1040 || at < 20) continue;
        if (*s.group) label(l, f_, s.group, r.x + 4, r.y - 18);
        panel(l, r);
        text(l, f_.semibold, s.name, r.x + 28, r.y + 39, 24, kInk);
        line_of(l, f_.regular, s.help, r.x + 28, r.y + 68, 20, r.w - 460, kMuted);
        const bool here = !rail_ && focus() == items[i].id;
        if (const bool * on = setting_switch(now, s.id)) {
            const Rect b{ r.x + r.w - 104, r.cy() - 20, 76, 40 };
            l.rounded_rect(b, 20, *on ? kIndigo : kEdge);
            l.circle(*on ? b.x + b.w - 20 : b.x + 20, b.cy(), 14, *on ? kObsidian : kMuted);
            text(l, f_.regular, *on ? "On" : "Off", b.x - 18, r.cy() + 8, 22, kMuted, Align::right);
        } else if (s.id == Set::clear_scratch || s.id == Set::clear_texts) {
            text(l, f_.semibold, fmt("%.1f GiB", s.id == Set::clear_texts ? live_.texts_gib : live_.scratch_gib), r.x + r.w - 28, r.cy() + 8, 23, kIndigoHi, Align::right);
        } else {
            const Choice c = setting_choice(settings_, s.id, live_);
            const float w = std::min(360.0f, f_.semibold.measure(c.now, 23));
            line_of(l, f_.semibold, c.now, r.x + r.w - 62, r.cy() + 8, 23, 360, kInk, Align::right);
            const auto arrow = [&](float ax, float turn, bool can) { l.triangle({ ax - 8, r.cy() - 7, 16, 14 }, here && can ? kIndigo : kEdge, 0, turn); };
            arrow(r.x + r.w - 36, 1.5708f, c.at + 1 < (int) c.values.size());
            arrow(r.x + r.w - 88 - w, -1.5708f, c.at > 0);
        }
    }
}

void Ui::draw_about(DrawList & l) const {
    const float x = kContentX, y = kContentY;
    logo(l, x, y + 30, 190, kIndigo, kIndigo);
    wordmark(l, x + 250, y + 52, 58, kInk);
    text(l, f_.regular, "Intelligence without overhead.", x + 250, y + 154, 26, kMuted);
    float at = y + 250;
    const auto row = [&](const char * k, const std::string & v) { text(l, f_.regular, k, x, at, 23, kMuted), text(l, f_.semibold, v, x + 300, at, 23, kInk), at += 46; };
    row("Version", VEYRA_APP_VERSION);
    if (!live_.newer.empty()) row("Newest version", live_.newer + ", at " + kSite);
    row("Made by", "ljcatherine");
    row("Source", "github.com/ljcatherine/veyra");
    row("Running", duration(live_.uptime_s));
    row("Engines", "Veyra for Veyra packs, llama.cpp for other GGUF models");
    at += 14;
    const char * credits[] = {
        "Veyra began as NexusAI, a remake of PS5LM Plus (GPL-3.0-or-later), and is developed on its own.",
        "Its engine builds on Quarkstar q36 (MIT). Other models run on llama.cpp (MIT).",
        "Graphics by Mesa's RADV (MIT). Interface toolkit ps5-homebrew-ui (GPL-3.0-or-later). Sensors by ps5-exporter (GPL-3.0-or-later).",
        "Typefaces Inter, Montserrat and DejaVu Sans Mono. Every licence is in the app's folder and its source.",
    };
    for (const char * c : credits) text(l, f_.regular, c, x, at, 22, kMuted), at += 38;
    for (const char * s : { "Star on GitHub", "Play the startup again" }) {
        const Rect b{ x + (*s == 'S' ? 0.0f : 384.0f), y + 740, 360, 72 };
        panel(l, b, true);
        text(l, f_.semibold, s, b.cx(), b.y + 45, 23, kInk, Align::center);
    }
}

// ---- over the pages -------------------------------------------------------------------------------------------------

void Ui::draw_dialog(DrawList & l, std::uint32_t glass) const {
    l.glass(glass, { 0, 0, 1920, 1080 }, 0, Color::rgb(0xFFFFFF)), l.rounded_rect({ 0, 0, 1920, 1080 }, 0, kObsidian.with_alpha(0.7f));
    const Dialog & d = dialog_;
    constexpr float kCell = 11, kCode = kCell * (kStarCode + 8);  // a QR code has four dots of white around it
    const float w = d.code ? 1080 : 960, x = 960 - w / 2, room = w - 112 - (d.code ? kCode + 48 : 0);
    const auto lines = f_.regular.font->wrap(d.body, 25, room);
    const auto notes = d.note.empty() ? std::vector<std::string>{} : f_.regular.font->wrap(d.note, 22, room);
    const float h = std::max(d.code ? kCode + 112 : 0, 236 + 37 * (float) lines.size() + (notes.empty() ? 0 : 18 + 32 * (float) notes.size()));
    const Rect r{ x, 540 - h / 2, w, h };
    l.shadow({ r.x, r.y + 14, r.w, r.h }, 22, 50, Color{ 0, 0, 0, 0.5f });
    l.bordered_rect(r, 22, kPanel, 1.5f, kEdge);
    text(l, f_.semibold, d.title, x + 56, r.y + 76, 34, kInk);
    float at = r.y + 128;
    for (const auto & s : lines) text(l, f_.regular, s, x + 56, at, 25, kMuted), at += 37;
    for (const auto & s : notes) text(l, f_.regular, s, x + 56, at + 14, 22, kFaint), at += 32;
    if (d.code) {
        const Rect c{ x + w - 56 - kCode, std::round(r.y + 56), kCode, kCode };
        l.rounded_rect(c, 14, Color::rgb(0xFFFFFF));
        for (int row = 0; row < kStarCode; row++)
            for (int at = 0, end; at < kStarCode; at = end + 1) {  // a run of dark dots at a time
                for (end = at; end < kStarCode && star_dot(row, end); end++) {}
                if (end > at) l.rounded_rect({ c.x + kCell * (float) (at + 4), c.y + kCell * (float) (row + 4), kCell * (float) (end - at), kCell }, 0, Color::rgb(0x000000));
            }
    }
    std::vector<hui::ui::Hint> hints;
    if (!d.yes.empty()) hints.push_back({ Button::cross, d.yes.c_str() });
    if (!d.third.empty()) hints.push_back({ Button::triangle, d.third.c_str() });
    hints.push_back({ Button::circle, d.no.c_str() });
    hui::ui::GlyphStyle st = hui::ui::GlyphStyle::mono(kInk, kRaised);
    st.edge = kEdge, st.label = kInk;
    hui::ui::HintLayout lay;
    lay.size = 40, lay.text_size = 25, lay.cy = r.y + r.h - 56;
    hui::ui::draw_hints(l, f_, st, hints.data(), (int) hints.size(), x + 56, false, lay);
}

void Ui::draw_keyboard(DrawList & l, std::uint32_t glass) const {
    const Rect r{ 0, 508, 1920, 572 };
    l.glass(glass, r, 0, Color::rgb(0xFFFFFF)), l.rounded_rect(r, 0, kObsidian.with_alpha(0.86f)), l.rounded_rect({ 0, 508, 1920, 1.5f }, 0, kEdge);
    const Keyboard & k = keys_;
    const Rect box{ 360, 534, 1200, 74 };
    l.bordered_rect(box, kRadius, kPanel, 2, kIndigo);
    // The text around the cursor: from the left until it no longer fits, then by its end.
    std::string before = k.text.substr(0, k.at);
    size_t cut = 0;
    while (f_.regular.measure(std::string_view(before).substr(cut), 27) > box.w - 90) cut += 4;
    const float cx = box.x + 28 + f_.regular.measure(std::string_view(before).substr(cut), 27);
    l.push_clip(box.inset(6));
    if (k.text.empty()) text(l, f_.regular, k.search ? "Search Hugging Face" : "Write a message", box.x + 40, box.y + 47, 27, kFaint);
    text(l, f_.regular, k.text.substr(cut), box.x + 28, box.y + 47, 27, kInk);
    if (std::fmod(clock_, 1.0f) < 0.6f || settings_.reduced_motion) l.rounded_rect({ cx + 1, box.y + 20, 3, 34 }, 1.5f, kIndigoHi);
    l.pop_clip();
    const float kw = 111, kh = 62, step = 121;
    const auto key = [&](const Rect & q, const std::string & s, bool on, bool lit) {
        l.rounded_rect(q, 10, on ? kIndigo : lit ? kEdge : kRaised);
        text(l, f_.semibold, s, q.cx(), q.cy() + 9, 25, on ? kObsidian : kInk, Align::center);
    };
    for (int row = 0; row < 4; row++)
        for (int c = 0; c < 10; c++) {
            char ch = keyboard_row(row, k.symbols)[c];
            if (k.shift) ch = (char) std::toupper((unsigned char) ch);
            key({ 360 + step * (float) c, 626 + 70.0f * (float) row, kw, kh }, std::string(1, ch), k.row == row && k.col == c, false);
        }
    const struct { int col, n; const char * s; bool lit; } last[] = { { 0, 2, "Shift", k.shift }, { 2, 2, k.symbols ? "abc" : "#+=", false }, { 4, 3, "Space", false }, { 7, 1, "Delete", false }, { 8, 2, k.search ? "Search" : "Send", false } };
    for (const auto & q : last) key({ 360 + step * (float) q.col, 906, step * (float) q.n - 10, kh }, q.s, k.row == 4 && keyboard_key(k.col) == keyboard_key(q.col), q.lit);
    const hui::ui::Hint hints[] = { { Button::cross, "Type" }, { Button::square, "Delete" }, { Button::triangle, "Space" }, { Button::l2, "Shift" }, { Button::r2, k.search ? "Search" : "Send" }, { Button::l1, "Cursor", Button::r1 }, { Button::circle, "Close" } };
    hui::ui::GlyphStyle st = hui::ui::GlyphStyle::mono(kInk, kRaised);
    st.edge = kEdge, st.label = kMuted;
    hui::ui::HintLayout lay;
    lay.size = 34, lay.text_size = 22, lay.cy = 1026, lay.item_gap = 34;
    hui::ui::draw_hints(l, f_, st, hints, 7, 360, false, lay);
}

void Ui::draw_busy(DrawList & l, std::uint32_t glass) const {
    l.glass(glass, { 0, 0, 1920, 1080 }, 0, Color::rgb(0xFFFFFF)), l.rounded_rect({ 0, 0, 1920, 1080 }, 0, kObsidian.with_alpha(0.78f));
    spinner(l, 960, 440, 46, clock_);
    text(l, f_.semibold, f_.semibold.font->fit(busy_title_, 38, 1500), 960, 572, 38, kInk, Align::center);
    text(l, f_.regular, f_.regular.font->fit(busy_text_, 25, 1500), 960, 622, 25, kMuted, Align::center);
}

// ---- one frame ------------------------------------------------------------------------------------------------------

void Ui::draw(Frame & frame) const {
    const float seen = startup_.reveal();
    frame.scene.rounded_rect({ 0, 0, 1920, 1080 }, 0, kObsidian);
    if (seen > 0) {
        DrawList & l = frame.scene;
        draw_rail(l);
        draw_header(l);
        // A page arrives with a short rise; the rail and the header stay.
        const float in = tween::cubic_out(page_age_ / 0.22f);
        l.push_opacity(in);
        l.push_transform(1, 0, 0, 0, (1 - in) * 18);
        const Rect v = view();
        {   // What does not scroll with a list: the searches, the model's facts.
            if (page_ == Page::discover) {
                const auto items = layout();
                for (const Item & i : items) {
                    if (i.id >= 2 + kChips) continue;
                    const bool on = i.id == chip_ + 2;
                    l.bordered_rect(i.r, 26, on ? kIndigo.with_alpha(0.2f) : kPanel, 1.5f, on ? kIndigo : kEdge);
                    if (i.id == 1) icon(l, Icon::search, i.r.x + 22, i.r.y + 14, 24, kMuted), text(l, f_.regular, "Search", i.r.x + 62, i.r.y + 34, 22, kMuted);
                    else text(l, on ? f_.semibold : f_.regular, kChipNames[i.id - 2], i.r.cx(), i.r.y + 34, 22, on ? kInk : kMuted, Align::center);
                }
                if (in_files_ && market_.open >= 0 && market_.open < (int) market_.repos.size()) {
                    const MarketRepo & m = market_.repos[(size_t) market_.open];
                    const bool table = m.qwen4() && market_.table_bytes;
                    line_of(l, f_.semibold, m.id, kContentX, kContentY + 106, 27, kContentW - (table ? 700 : 0), kInk);
                    if (table) text(l, f_.regular, fmt("The first one also brings %.0f GiB of n-grams, which all share", (double) market_.table_bytes / kGiB), kContentX + kContentW, kContentY + 105, 21, kMuted, Align::right);
                }
                if (market_.busy && !market_.repos.empty()) spinner(l, kContentX + kContentW - 20, kContentY + 26, 13, clock_);
            }
            if (page_ == Page::library && !live_.models.empty()) {
                const ModelRow * m = model(focus());
                if (!m) m = &live_.models[0];
                const Rect r{ kContentX + 976, kContentY, 492, kContentH };
                panel(l, r);
                float y = r.y + 56;
                for (const auto & s : name_lines(f_.semibold, m->label, 28, r.w - 56, 3)) text(l, f_.semibold, s, r.x + 28, y, 28, kInk), y += 36;
                y += 20;
                const auto fact = [&](const char * k, const std::string & s) {
                    if (s.empty()) return;
                    text(l, f_.regular, k, r.x + 28, y, 20, kFaint), y += 30;
                    int lines = 0;
                    for (const auto & t : f_.regular.font->wrap(s, 23, r.w - 56)) if (lines++ < 5) text(l, f_.regular, t, r.x + 28, y, 23, kInk), y += 31;
                    y += 18;
                };
                fact(m->fits ? "On this console" : "Why it cannot load", m->plan);
                fact("Engine", m->paged ? "Veyra, with the experts it needs read from the drive" : m->veyra ? "Veyra" : "llama.cpp");
                fact("Family", m->preset.empty() ? m->arch : m->preset);
                fact("Size", m->size_gib > 0 ? fmt("%.2f GiB", m->size_gib) : "");
                fact("File", m->file);
            }
        }
        const bool own = page_ == Page::chat;  // the chat keeps its own place
        if (!own) l.push_clip({ v.x - 40, v.y - 10, v.w + 80, v.h + 12 }), l.push_transform(1, 0, 0, 0, -scroll_[(size_t) page_].offset());
        switch (page_) {
            case Page::home: draw_home(l); break;
            case Page::chat: draw_chat(l); break;
            case Page::history: draw_history(l); break;
            case Page::library: draw_library(l); break;
            case Page::discover: draw_discover(l); break;
            case Page::downloads: draw_downloads(l); break;
            case Page::speed: draw_speed(l); break;
            case Page::console: draw_console(l); break;
            case Page::connect: draw_connect(l); break;
            case Page::log: draw_log(l); break;
            case Page::settings: draw_settings(l); break;
            case Page::about: draw_about(l); break;
        }
        if (!own) l.pop_transform(), l.pop_clip();
        l.pop_transform();
        l.pop_opacity();
        if (ring_set_) {
            Rect r = ring_.value();
            r.x += std::sin(clock_ * 60) * 5 * refusal_.value * (settings_.reduced_motion ? 0 : 1);
            focus_ring(l, r, seen);
        }
        draw_hints(l);
    }
    DrawList & o = frame.overlay;
    if (startup_.running()) {
        frame.glass = seen > 0;
        if (seen > 0) o.glass(frame.glass_texture, { 0, 0, 1920, 1080 }, 0, Color::rgb(0xFFFFFF).with_alpha(1 - tween::smoothstep((seen - 0.35f) / 0.65f)));
        startup_.draw(o, f_);
    } else if (dialog_.open) frame.glass = true, draw_dialog(o, frame.glass_texture);
    else if (busy()) frame.glass = true, draw_busy(o, frame.glass_texture);
    else if (keys_.open) frame.glass = true, draw_keyboard(o, frame.glass_texture);
}

}  // namespace veyra::ui
