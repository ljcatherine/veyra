// The screen's behaviour: focus, buttons, dialogs and the keyboard. How it looks is in screens.cpp.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "screen/app_ui.hpp"
#include "screen/rows.hpp"

#include <cctype>
#include <cmath>

namespace veyra::ui {

using hui::Action;
using hui::Direction;
using hui::audio::Cue;

// ---- settings -------------------------------------------------------------------------------------------------------

const std::vector<SettingRow> & setting_rows() {
    static const std::vector<SettingRow> rows = {
        { "Models", Set::auto_load, "Load a model when Veyra opens", "Off: the app opens without one." },
        { "", Set::default_model, "Model to load", "One of the models in the library." },
        { "", Set::ctx_cap, "Longest context", "The most a conversation may hold. Memory for it is taken as it grows. Applies at the next load." },
        { "", Set::kv_type, "Context precision", "Auto takes the best that fits. Lower precision leaves room for a longer context." },
        { "", Set::download_dir, "Save downloads to", "Internal storage, or an M.2 or USB drive that is connected." },
        { "Chat", Set::thinking, "Think before answering", "Better answers to hard questions, and a longer wait for the first word." },
        { "", Set::tools, "File tools in the browser chat", "The model may read and write files in the scratch folder. llama.cpp models only, at the next load." },
        { "", Set::scratch_limit, "Warn when the scratch folder passes", "A notification, once each time it grows past this." },
        { "", Set::clear_scratch, "Clear the scratch folder", "Deletes everything the file tools wrote." },
        { "Engine", Set::drafts, "Draft tokens", "Guesses the next tokens and keeps the right ones. Same text, more speed. Applies at the next load." },
        { "", Set::kept_texts, "Keep read texts on the drive", "A long conversation is read once, also after a restart. They are not encrypted. Applies at the next load." },
        { "", Set::clear_texts, "Delete the kept texts", "Conversations stay. A long one is read once more when it goes on." },
        { "Screen and sound", Set::startup_animation, "Startup animation", "Any button skips it." },
        { "", Set::startup_sound, "Startup sound", "A short chime when the logo comes together." },
        { "", Set::sounds, "Interface sounds", "Quiet clicks and tones while you move." },
        { "", Set::reduced_motion, "Reduced motion", "Pages and highlights change at once, and the startup is a short fade." },
        { "Support", Set::updates, "Tell me about new versions", "Asks veyra.liamjc.dev for the newest version's number when Veyra opens and once a day. Installs nothing." },
        { "", Set::kernel_log, "Kernel log in debug reports", "Collected while the app runs. It can show network addresses and account IDs." },
    };
    return rows;
}

bool * setting_switch(Settings & s, Set id) {
    switch (id) {
        case Set::auto_load: return &s.auto_load;
        case Set::thinking: return &s.thinking;
        case Set::tools: return &s.tools;
        case Set::drafts: return &s.drafts;
        case Set::startup_animation: return &s.startup_animation;
        case Set::startup_sound: return &s.startup_sound;
        case Set::sounds: return &s.sounds;
        case Set::reduced_motion: return &s.reduced_motion;
        case Set::updates: return &s.updates;
        case Set::kernel_log: return &s.kernel_log;
        default: return nullptr;
    }
}

Choice setting_choice(const Settings & s, Set id, const Live & live) {
    Choice c;
    const auto find = [&](const std::string & now) {
        for (size_t i = 0; i < c.values.size(); i++) if (c.values[i] == now) c.at = (int) i;
    };
    if (id == Set::default_model) {
        c.names = { "None" }, c.values = { "" };
        for (const auto & m : live.models) if (m.fits) c.names.push_back(m.label), c.values.push_back(m.file);
        find(s.default_model);
        if (c.at < 0) c.now = "Not found";
    } else if (id == Set::ctx_cap) {
        for (int k : { 8, 16, 32, 64, 128, 256, 512 }) c.names.push_back(fmt("%dk tokens", k)), c.values.push_back(std::to_string(k * 1024));
        find(std::to_string(s.ctx_cap));
    } else if (id == Set::kv_type) {
        c.names = { "Auto", "Full (f16)", "8 bit", "4 bit" }, c.values = { "auto", "f16", "q8_0", "q4_0" };
        find(s.kv_type);
    } else if (id == Set::scratch_limit) {
        for (int k : { 1, 2, 5, 10, 20 }) c.names.push_back(fmt("%d GiB", k)), c.values.push_back(std::to_string(k));
        find(std::to_string(s.scratch_limit_gib));
    } else if (id == Set::kept_texts) {
        c.names = { "Off" }, c.values = { "0" };
        for (int k : { 4, 8, 16, 32, 64 }) c.names.push_back(fmt("Up to %d GiB", k)), c.values.push_back(std::to_string(k));
        find(std::to_string(s.kept_texts_gib));
        if (c.at < 0) c.now = fmt("Up to %d GiB", (int) s.kept_texts_gib);
    } else if (id == Set::download_dir) {
        for (const auto & d : live.drives) c.names.push_back(d.name), c.values.push_back(d.models);
        find(s.download_dir);
        if (c.at < 0) c.now = "Not connected";
    }
    if (c.at >= 0) c.now = c.names[(size_t) c.at];
    return c;
}

static void set_choice(Settings & s, Set id, const std::string & v) {
    switch (id) {
        case Set::default_model: s.default_model = v; break;
        case Set::ctx_cap: s.ctx_cap = (uint32_t) std::stoul(v); break;
        case Set::kv_type: s.kv_type = v; break;
        case Set::scratch_limit: s.scratch_limit_gib = (uint32_t) std::stoul(v); break;
        case Set::kept_texts: s.kept_texts_gib = (uint32_t) std::stoul(v); break;
        case Set::download_dir: s.download_dir = v; break;
        default: break;
    }
}

// ---- small state ----------------------------------------------------------------------------------------------------

void Ui::go(Page p) {
    if (p == page_) return;
    last_[(size_t) section_of(p)] = p;
    page_ = p, page_age_ = settings_.reduced_motion ? 1.0f : 0.0f, ring_set_ = false, rail_at_ = section_of(p), key_shown_ = false;
}

void Ui::ask_storage(std::string title_id, std::string room, std::string firmware) {
    Dialog d;
    d.title = "Veyra cannot reach this console's storage";
    d.body = "Nothing on this console opened /data to the app" + (firmware.empty() ? std::string() : " (firmware " + firmware + ")") +
             ". To use internal storage, USB and M.2 drives, update ShadowMountPlus to v1.7-beta5fix1 or newer, or with OnionHEN add " + title_id +
             " to app_jailbreak.exact_title_ids in /data/OnionHEN/config.ini. Then open Veyra again.";
    d.note = "Or go on with the app's own space of " + room + ". Deleting the app deletes the models in it.";
    d.yes = "Close Veyra", d.no = "Use the app's own space";
    d.on_yes.kind = Request::storage_hen, d.on_no = 1, d.open = true;
    dialog_ = std::move(d);
}

void Ui::ask_updates() {
    Dialog d;
    d.title = "Should Veyra tell you about new versions?";
    d.body = "It would ask veyra.liamjc.dev, its own website, for the number of the newest version when it opens and once a day. The site sees your network address and this version, as with every visit. Nothing is installed.";
    d.note = "This question comes once. The answer can be changed under Settings.";
    d.yes = "Yes", d.no = "No", d.updates = d.open = true;
    dialog_ = std::move(d);
}

void Ui::set_logs(std::vector<std::string> app, std::vector<std::string> engine) { app_log_ = std::move(app), engine_log_ = std::move(engine); }

int log_level(const std::string & line) {
    std::string low = line;
    for (char & c : low) c = (char) std::tolower((unsigned char) c);
    const auto has = [&](const char * w) { return low.find(w) != std::string::npos; };
    if (line.find(" E ") != std::string::npos || has("error") || has("failed") || has("exception") || has("fatal") || has("abort")) return 2;
    return line.find(" W ") != std::string::npos || has("warn") ? 1 : 0;
}

std::vector<std::string> Ui::log_view() const {
    const auto & all = log_engine_ ? engine_log_ : app_log_;
    if (!log_errors_) return all;
    std::vector<std::string> out;
    for (const auto & l : all) if (log_level(l)) out.push_back(l);
    return out;
}

const ModelRow * Ui::model(int id) const {
    const int i = id - kRow;
    return i >= 0 && i < (int) live_.models.size() ? &live_.models[(size_t) i] : nullptr;
}

// ---- layout ---------------------------------------------------------------------------------------------------------

Rect Ui::view() const {
    switch (page_) {
        case Page::chat: return { kContentX, kContentY, kContentW, 744 };
        case Page::library: return { kContentX, kContentY, 956, kContentH };
        case Page::discover: return { kContentX, kContentY + (in_files_ ? 136 : 72), kContentW, kContentH - (in_files_ ? 136 : 72) };
        default: return { kContentX, kContentY, kContentW, kContentH };
    }
}

std::vector<Ui::Item> Ui::layout() const {
    std::vector<Item> v;
    const float x = kContentX, y = kContentY, w = kContentW;
    const auto rows = [&](int first, size_t n, float x0, float y0, float w0, float h, float gap = 12) {
        for (size_t i = 0; i < n; i++) v.push_back({ first + (int) i, { x0, y0 + (float) i * (h + gap), w0, h } });
    };
    switch (page_) {
        case Page::home:
            v.push_back({ kHomeSpeed, { x, y, 960, 424 }, false });
            v.push_back({ kHomeMemory, { x + 980, y, 488, 202 }, false });
            v.push_back({ kHomeLoad, { x + 980, y + 222, 488, 202 }, false });
            v.push_back({ kHomeChat, { x, y + 444, 470, 92 }, false });
            for (int i = 0; i < std::min(3, (int) chat_.history.size()); i++) v.push_back({ kRow + i, { x, y + 548 + 97.0f * (float) i, 470, 85 }, false });
            v.push_back({ kHomeModel, { x + 490, y + 444, 470, 382 }, false });
            v.push_back({ kHomeConnect, { x + 980, y + 444, 488, 382 }, false });
            break;
        case Page::chat: v.push_back({ 1, { x, 908, w, 76 }, false }); break;
        case Page::history: rows(kRow, chat_.history.size(), x, y, w, 88); break;
        case Page::library: rows(kRow, live_.models.size(), x, y, 956, 96); break;
        case Page::discover: {
            float at = x + 224;
            v.push_back({ 1, { x, y, 212, 52 }, false });
            for (int i = 0; i < kChips; i++) {
                const float cw = f_.semibold.measure(kChipNames[i], 22) + 44;
                v.push_back({ 2 + i, { at, y, cw, 52 }, false }), at += cw + 12;
            }
            if (in_files_ && market_.open >= 0 && market_.open < (int) market_.repos.size())
                rows(kFile, market_.repos[(size_t) market_.open].files.size(), x, y + 136, w, 84);
            else if (!in_files_) rows(kRow, market_.repos.size(), x, y + 72, w, 76);
            break;
        }
        case Page::downloads: rows(kRow, market_.downloads.size(), x, y, w, 120); break;
        case Page::speed:
            v.push_back({ 1, { x, y, w, 360 } });
            v.push_back({ 2, { x, y + 380, w, 150 } });
            if (live_.experts) v.push_back({ 3, { x, y + 550, w, 150 } });
            v.push_back({ 4, { x, y + (live_.experts ? 720.0f : 550.0f), w, 286 } });
            break;
        case Page::console:
            v.push_back({ 1, { x, y, w, 250 } });
            v.push_back({ 2, { x, y + 270, 724, 300 } });
            v.push_back({ 3, { x + 744, y + 270, 724, 300 } });
            v.push_back({ 4, { x, y + 590, w, 96 + 62.0f * (float) std::max<size_t>(1, live_.drives.size()) } });
            break;
        case Page::connect:
            v.push_back({ 1, { x, y, 724, 250 }, false });
            v.push_back({ 2, { x + 744, y, 724, 250 }, false });
            v.push_back({ 3, { x, y + 270, w, 270 }, false });
            v.push_back({ 4, { x, y + 560, w, 276 }, false });
            break;
        case Page::log:
            v.push_back({ 1, { x, y, 476, 88 }, false });
            v.push_back({ 2, { x + 496, y, 476, 88 }, false });
            v.push_back({ 3, { x + 992, y, 476, 88 }, false });
            v.push_back({ 4, { x, y + 108, w, 728 }, false });
            break;
        case Page::settings: {
            float at = y;
            int   i = 0;
            for (const auto & r : setting_rows()) {
                if (*r.group) at += i ? 74 : 44;
                v.push_back({ kRow + i++, { x, at, w, 88 } }), at += 98;
            }
            break;
        }
        case Page::about: v.push_back({ 1, { x, y + 740, 360, 72 }, false }), v.push_back({ 2, { x + 384, y + 740, 360, 72 }, false }); break;
    }
    return v;
}

const Ui::Item * Ui::find(const std::vector<Item> & items, int id) const {
    for (const auto & i : items) if (i.id == id) return &i;
    return nullptr;
}

// ---- buttons --------------------------------------------------------------------------------------------------------

void Ui::move(Direction d, bool repeat) {
    if (rail_) {
        const int next = rail_at_ + (d == Direction::down) - (d == Direction::up);
        if (d == Direction::right) rail_ = false, cue_->play(Cue::select);
        else if (next == rail_at_ || next < 0 || next >= kSectionCount) { if (!repeat) refuse(); }
        else rail_at_ = next, go_section(next), ring_set_ = true, cue_->play(Cue::focus, 1.1f - 0.03f * (float) next);
        return;
    }
    const auto items = layout();
    const Item * from = find(items, focus());
    if (page_ == Page::settings && from && (d == Direction::left || d == Direction::right)) return step(focus() - kRow, d == Direction::right ? 1 : -1, repeat);
    if (page_ == Page::chat && (d == Direction::up || d == Direction::down)) {
        auto & s = scroll_[(size_t) page_].position;  // how far up from the newest line
        const float want = std::clamp(s.target + (d == Direction::up ? 140.0f : -140.0f), 0.0f, std::max(0.0f, chat_height() - view().h));
        if (want == s.target) { if (!repeat) refuse(); }
        else s.target = want;
        return;
    }
    if (page_ == Page::log && focus() == 4 && (d == Direction::up || d == Direction::down)) {
        const int was = log_up_;
        scroll_log(d == Direction::up ? 8 : -8);
        if (log_up_ != was || d == Direction::down) return;  // up from the oldest line goes to the buttons
    }
    const Item * best = nullptr;
    float least = 1e9f;
    for (const auto & to : items) {
        if (!from || to.id == from->id) continue;
        const Rect a = from->r, b = to.r;
        const float ahead = d == Direction::right ? b.x - (a.x + a.w) : d == Direction::left ? a.x - (b.x + b.w)
                          : d == Direction::down ? b.y - (a.y + a.h) : a.y - (b.y + b.h);
        if (ahead < -1) continue;
        const bool across = d == Direction::left || d == Direction::right;
        const float a0 = across ? a.y : a.x, a1 = a0 + (across ? a.h : a.w), b0 = across ? b.y : b.x, b1 = b0 + (across ? b.h : b.w);
        const float gap = std::max(0.0f, std::max(a0 - b1, b0 - a1));
        if (across && gap > 0) continue;  // sideways only to what lies beside
        const float score = ahead + 3 * gap + 0.01f * std::abs((a0 + a1 - b0 - b1) / 2);
        if (score < least) least = score, best = &to;
    }
    if (best) focus() = best->id, cue_->play(Cue::focus, 1.1f - 0.2f * (best->r.y - kContentY) / kContentH, 0, 0.9f);
    else if (d == Direction::left) rail_ = true, rail_at_ = section_of(page_), cue_->play(Cue::back);
    else if (!repeat) refuse();
}

void Ui::step(int row, int by, bool repeat) {
    const SettingRow & r = setting_rows()[(size_t) row];
    if (bool * on = setting_switch(settings_, r.id)) {
        if (*on == (by > 0)) { if (!repeat) refuse(); return; }
        if (r.id == Set::kernel_log && by > 0) {
            Dialog d;
            d.title = "Add the kernel log to debug reports?";
            d.body = "While Veyra runs it keeps the last part of the console's kernel log. That log names other apps and services, and it can show network addresses and account IDs.";
            d.note = "It stays on this console until you share a report. Needs klogsrv.";
            d.yes = "Turn it on", d.no = "Cancel", d.on_yes.kind = Request::settings, d.klog = true;
            return ask(d);
        }
        *on = by > 0;
        cue_->play(Cue::toggle, by > 0 ? 1.08f : 0.94f);
    } else {
        const Choice c = setting_choice(settings_, r.id, live_);
        const int next = c.at + by;
        if (next < 0 || next >= (int) c.values.size()) { if (!repeat) refuse(); return; }
        set_choice(settings_, r.id, c.values[(size_t) next]);
        cue_->play(Cue::slider, 1 + 0.05f * (float) by);
    }
    request_.kind = Request::settings;
}

void Ui::ask_report() {
    if (settings_.debug_report_seen) { request_.kind = Request::debug_report, cue_->play(Cue::saved); return; }
    Dialog d;
    d.title = "Create a debug report?";
    d.body = "One text file with the app's logs and settings, the models and drives it sees, and the end of ShadowMountPlus's log, which lists the games it mounts.";
    d.note = "No chats, prompts or keys are in it. Read it before you share it.";
    d.yes = "Create it", d.no = "Cancel", d.on_yes.kind = Request::debug_report, d.seen = true;
    ask(d);
}

void Ui::start_download(const std::string & dir) {
    Request r;
    r.kind = Request::market_download, r.path = dir, r.repo = market_.open, r.file = focus() - kFile;
    if (live_.model_label.empty() || live_.free_gib >= 2) { request_ = r, cue_->play(Cue::complete); return; }
    Dialog d;
    d.title = "Download while a model is loaded?";
    d.body = live_.model_label + " holds most of the memory. The download works beside it, but it is faster and safer without it.";
    d.yes = "Download now", d.no = "Cancel", d.third = "Unload first";
    d.on_yes = r, d.on_third = r, d.on_third.kind = Request::market_download_unload;
    ask(d);
}

void Ui::write(bool search) {
    if (keys_.search != search) keys_.text.clear();
    keys_.open = true, keys_.search = search, keys_.at = keys_.text.size(), keys_.symbols = false;
    keys_.shift = keys_.text.empty() && !search;
    cue_->play(Cue::modal_open);
}

void Ui::press(int id, Action a) {
    const bool cross = a == Action::confirm, square = a == Action::west, triangle = a == Action::north;
    const auto open_page = [&](Page p) { go(p), rail_ = false, cue_->play(Cue::open); };
    const auto open_chat = [&](int row) {
        if (chat_.busy || row >= (int) chat_.history.size()) return refuse();
        request_.kind = Request::chat_open, request_.path = chat_.history[(size_t) row].id;
        scroll_[(size_t) Page::chat].position.snap(0);
        open_page(Page::chat);
    };
    switch (page_) {
        case Page::home:
            if (!cross) return;
            if (id == kHomeSpeed) open_page(Page::speed);
            else if (id == kHomeMemory || id == kHomeLoad) open_page(Page::console);
            else if (id == kHomeModel) open_page(Page::library);
            else if (id == kHomeConnect) open_page(Page::connect);
            else if (id >= kRow) open_chat(id - kRow);
            else {
                open_page(Page::chat);
                if (!chat_.busy) request_.kind = Request::chat_new;
            }
            return;
        case Page::chat:
            if (cross && live_.state == ServerState::no_model) return open_page(Page::library);
            if (cross) return chat_.busy || !serving() ? refuse() : write(false);
            if (square) {
                if (!chat_.busy) return refuse();
                request_.kind = Request::chat_stop;
                return cue_->play(Cue::back);
            }
            if (chat_.busy || chat_.messages.empty()) return refuse();
            request_.kind = Request::chat_new, cue_->play(Cue::open);
            scroll_[(size_t) page_].position.snap(0);
            return;
        case Page::history: {
            const int row = id - kRow;
            if (row < 0 || row >= (int) chat_.history.size()) return;
            if (cross) open_chat(row);
            if (square) {
                Dialog d;
                d.title = "Delete this conversation?", d.body = chat_.history[(size_t) row].title, d.note = "This cannot be undone.";
                d.yes = "Delete", d.no = "Keep it", d.on_yes.kind = Request::chat_delete, d.on_yes.path = chat_.history[(size_t) row].id;
                ask(d);
            }
            return;
        }
        case Page::connect:
            if (cross && id == 2) key_shown_ = !key_shown_, cue_->play(Cue::toggle);
            return;
        case Page::log:
            if (!cross) return;
            if (id == 1) ask_report();
            if (id == 2) log_engine_ = !log_engine_, log_up_ = 0, cue_->play(Cue::toggle);
            if (id == 3) log_errors_ = !log_errors_, log_up_ = 0, cue_->play(Cue::toggle);
            return;
        case Page::settings: {
            if (!cross) return;
            const Set set = setting_rows()[(size_t) (id - kRow)].id;
            if (const bool * on = setting_switch(settings_, set)) return step(id - kRow, *on ? -1 : 1, false);
            if (set == Set::clear_scratch) {
                Dialog d;
                d.title = "Clear the scratch folder?", d.body = fmt("It holds %.1f GiB that the file tools wrote.", live_.scratch_gib);
                d.note = "This cannot be undone.", d.yes = "Clear it", d.no = "Keep it", d.on_yes.kind = Request::clear_scratch;
                return ask(d);
            }
            if (set == Set::clear_texts) {
                Dialog d;
                d.title = "Delete the kept texts?", d.body = fmt("They take %.1f GiB: what models have read of long conversations, so that they need not read it again.", live_.texts_gib);
                d.note = "Your conversations stay.", d.yes = "Delete them", d.no = "Keep them", d.on_yes.kind = Request::clear_texts;
                return ask(d);
            }
            return step(id - kRow, 1, false);  // a choice: the next one
        }
        case Page::about:
            if (!cross) return;
            if (id == 1) {
                Dialog d;
                d.title = "Star Veyra on GitHub", d.no = "Close", d.code = true;
                d.body = "Point your phone's camera at the code. It opens github.com/ljcatherine/veyra, and the star is at the top of the page.";
                d.note = "A star helps others to find Veyra. It needs a GitHub account.";
                return ask(d);
            }
            startup_.start(settings_.reduced_motion);
            return;
        case Page::library: case Page::discover: case Page::downloads: break;
        default: return;
    }
    // Models.
    const auto no = [&] { cue_->play(Cue::error), refusal_.trigger(); };
    if (page_ == Page::library) {
        const ModelRow * m = model(id);
        if (m && square) {
            if (m->current || !m->own) return refuse();
            Dialog d;
            d.title = "Delete this model?", d.body = m->label, d.note = fmt("%.1f GiB on ", m->size_gib) + m->drive + ". This cannot be undone.";
            d.yes = "Delete", d.no = "Keep it", d.on_yes.kind = Request::delete_model, d.on_yes.path = m->file;
            return ask(d);
        }
        if (!m || !cross) return;
        if (m->whole) {
            Dialog d;
            d.title = "Take this model apart?";
            d.body = "Veyra reads this kind of model in pieces, which it makes from the file. They need as much room as the file does.";
            d.note = "The file stays. Once the model runs you can delete it here.";
            d.yes = "Start", d.no = "Cancel", d.on_yes.kind = Request::take_apart, d.on_yes.path = m->file;
            return ask(d);
        }
        if (!m->current && !m->fits) return no();
        request_.kind = m->current ? Request::unload : Request::load, request_.path = m->file;
        cue_->play(m->current ? Cue::back : Cue::launch);
    } else if (page_ == Page::discover) {
        if (triangle || (cross && id == 1)) return write(true);
        if (cross && id >= 2 && id < 2 + kChips) {
            chip_ = id - 2, in_files_ = false, request_.kind = Request::market_search, request_.path = chip_ ? kChipNames[chip_] : "";
            return cue_->play(Cue::tab);
        }
        if (id >= kFile) {
            if (market_.open < 0 || market_.open >= (int) market_.repos.size()) return;
            const auto & files = market_.repos[(size_t) market_.open].files;
            if (id - kFile >= (int) files.size()) return;
            const MarketFile & file = files[(size_t) (id - kFile)];
            if (square) {
                if (file.fits >= 0) return refuse();
                request_.kind = Request::market_plan, request_.repo = market_.open, request_.file = id - kFile;
                return cue_->play(Cue::select);
            }
            if (!cross) return;
            if (file.fits == 0) return no();
            const uint64_t table = market_.repos[(size_t) market_.open].qwen4() ? market_.table_bytes : 0;
            const double need = (double) (file.all_bytes() + table) / 1073741824.0 + 1;  // and 1 GiB to spare, as the download wants
            const Drive * to = nullptr, * other = nullptr;
            for (const auto & d : live_.drives) {
                if (d.models == settings_.download_dir) to = &d;
                else if (d.free >= need && (!other || d.free > other->free)) other = &d;
            }
            if (to && (to->total <= 0 || to->free >= need)) return start_download("");
            Dialog d;
            d.title = to ? "Not enough room there" : "That drive is not connected";
            d.body = to ? fmt("%s has %.1f GiB free. This file needs %.1f GiB.", to->name.c_str(), to->free, need)
                        : "Settings saves downloads to a drive that is not there now.";
            d.no = "Cancel";
            if (other) {
                d.note = fmt("%s has %.0f GiB free.", other->name.c_str(), other->free), d.yes = "Save it there";
                d.on_yes.kind = Request::market_download, d.on_yes.path = other->models, d.on_yes.repo = market_.open, d.on_yes.file = id - kFile;
            }
            return ask(d);
        }
        if (cross && id >= kRow && id - kRow < (int) market_.repos.size()) {
            request_.kind = Request::market_open, request_.repo = id - kRow;
            in_files_ = true, focus() = kFile, scroll_[(size_t) page_].position.snap(0), cue_->play(Cue::open);
        }
    } else {
        const int i = id - kRow;
        if (i < 0 || i >= (int) market_.downloads.size()) return;
        const Download & d = market_.downloads[(size_t) i];
        if (cross) {
            if (d.state == DownloadState::done) return refuse();
            const bool stopped = d.state == DownloadState::paused || d.state == DownloadState::failed;
            request_.kind = stopped ? Request::download_resume : Request::download_pause, request_.repo = i;
            cue_->play(stopped ? Cue::complete : Cue::select);
        } else if (square) {
            Request r;
            r.kind = Request::download_remove, r.repo = i;
            if (d.state == DownloadState::done) { request_ = r, cue_->play(Cue::back); return; }
            Dialog q;
            q.title = "Cancel this download?", q.body = d.name(), q.note = fmt("%.1f GiB that were fetched are deleted.", (double) d.done / 1073741824.0);
            q.yes = "Cancel it", q.no = "Keep it", q.on_yes = r;
            ask(q);
        }
    }
}

// ---- the keyboard ---------------------------------------------------------------------------------------------------

const char * keyboard_row(int row, bool symbols) {
    static constexpr const char * letters[] = { "1234567890", "qwertyuiop", "asdfghjkl'", "zxcvbnm,.?" };
    static constexpr const char * signs[] = { "1234567890", "!@#$%^&*()", "-_=+[]{}\\|", ";:\"`~<>/!?" };
    return (symbols ? signs : letters)[row];
}

void Ui::type(const hui::InputFrame & in) {
    Keyboard & k = keys_;
    const auto put = [&](char c) { k.text.insert(k.at++, 1, c), cue_->play(Cue::type); };
    const auto erase = [&] {
        if (!k.at) return refuse();
        k.text.erase(--k.at, 1), cue_->play(Cue::erase);
    };
    const auto done = [&] {
        const size_t from = k.text.find_first_not_of(' ');
        if (from == std::string::npos) return refuse();
        request_.path = k.text.substr(from), request_.kind = k.search ? Request::market_search : Request::chat_send;
        if (k.search) chip_ = -1, in_files_ = false;
        else scroll_[(size_t) Page::chat].position.snap(0);
        k.text.clear(), k.at = 0, k.open = false, cue_->play(Cue::launch);
    };
    if (in.nav != Direction::none) {
        if (in.nav == Direction::up || in.nav == Direction::down) k.row = (k.row + (in.nav == Direction::down ? 1 : 4)) % 5;
        else {
            const int by = in.nav == Direction::right ? 1 : 9, was = keyboard_key(k.col);
            do k.col = (k.col + by) % 10; while (k.row == 4 && keyboard_key(k.col) == was);
        }
        cue_->play(Cue::tick);
    }
    if (in.is_pressed(Action::west)) erase();
    if (in.is_pressed(Action::north)) put(' ');
    if (in.is_pressed(Action::jump_prev)) k.shift = !k.shift, cue_->play(Cue::toggle);
    if (in.is_pressed(Action::page_prev) && k.at) k.at--;
    if (in.is_pressed(Action::page_next) && k.at < k.text.size()) k.at++;
    if (in.is_pressed(Action::jump_next) || in.is_pressed(Action::menu)) return done();
    if (in.is_pressed(Action::confirm)) {
        if (k.row < 4) {
            const char c = keyboard_row(k.row, k.symbols)[k.col];
            put(k.shift ? (char) std::toupper((unsigned char) c) : c), k.shift = false;
        } else switch (keyboard_key(k.col)) {
            case 0: k.shift = !k.shift, cue_->play(Cue::toggle); break;
            case 1: k.symbols = !k.symbols, cue_->play(Cue::toggle); break;
            case 2: put(' '); break;
            case 3: erase(); break;
            default: return done();
        }
    }
    if (in.is_pressed(Action::back)) k.open = false, cue_->play(Cue::modal_close);  // the text stays for next time
}

// ---- one frame ------------------------------------------------------------------------------------------------------

void Ui::update(const hui::InputFrame & in, float dt, hui::ui::Feedback & feedback) {
    cue_ = &feedback;
    clock_ += dt, page_age_ += dt;
    refusal_.update(dt, 10);
    if (startup_.running()) {
        if (in.pressed) startup_.skip();
        if (startup_.update(dt) && settings_.startup_sound) feedback.play(Cue::welcome);
    } else if (dialog_.open) {
        const Dialog d = dialog_;
        if (in.is_pressed(Action::confirm) && !d.yes.empty()) {
            dialog_.open = false, request_ = d.on_yes, feedback.play(Cue::saved);
            if (d.seen) settings_.debug_report_seen = true;
            if (d.klog) settings_.kernel_log = true;
            if (d.updates) settings_.updates = settings_.updates_asked = true, request_.kind = Request::settings;
        } else if (in.is_pressed(Action::north) && !d.third.empty()) dialog_.open = false, request_ = d.on_third, feedback.play(Cue::saved);
        else if (in.is_pressed(Action::back)) {
            dialog_.open = false, feedback.play(Cue::modal_close);
            if (d.on_no) request_.kind = Request::storage_app;
            if (d.updates) settings_.updates_asked = true, request_.kind = Request::settings;
        }
    } else if (!busy() && keys_.open) type(in);
    else if (!busy()) {
        const int turn = (int) in.is_pressed(Action::page_next) - (int) in.is_pressed(Action::page_prev);
        const int flip = (int) in.is_pressed(Action::jump_next) - (int) in.is_pressed(Action::jump_prev);
        if (turn) {
            go_section((section_of(page_) + turn + kSectionCount) % kSectionCount), feedback.play(Cue::tab);
        } else if (flip) {
            const Page to = (Page) ((int) page_ + flip);
            if ((int) to < 0 || (int) to >= kPages || section_of(to) != section_of(page_)) refuse();
            else go(to), feedback.play(Cue::tab);
        } else if (in.nav != Direction::none) move(in.nav, in.nav_repeat);
        else if (rail_ && in.is_pressed(Action::confirm)) rail_ = false, feedback.play(Cue::select);
        else if (in.is_pressed(Action::back)) {
            if (page_ == Page::discover && in_files_ && !rail_)
                in_files_ = false, focus() = kRow + std::max(0, market_.open), ring_set_ = false, feedback.play(Cue::back);
            else if (!rail_) rail_ = true, rail_at_ = section_of(page_), feedback.play(Cue::back);
            else if (page_ != Page::home) go(Page::home), ring_set_ = true, feedback.play(Cue::back);
        } else if (!rail_) {
            for (Action a : { Action::confirm, Action::west, Action::north })
                if (in.is_pressed(a)) { press(focus(), a); break; }
        }
        if (page_ == Page::log && std::abs(in.stick2_y) > 0.3f) scroll_log(in.stick2_y < 0 ? 1 : -1);
        if (page_ == Page::chat && std::abs(in.stick2_y) > 0) {
            auto & s = scroll_[(size_t) page_].position;
            s.target = std::clamp(s.target - in.stick2_y * 1800 * dt, 0.0f, std::max(0.0f, chat_height() - view().h));
        }
    }
    // The first look at Discover asks for the popular list, and the file in focus is checked by itself.
    if (request_.kind == Request::none && page_ == Page::discover) {
        if (!searched_) searched_ = true, request_.kind = Request::market_search;
        else if (in_files_ && !market_.busy && market_.open >= 0 && market_.open < (int) market_.repos.size()) {
            const auto & files = market_.repos[(size_t) market_.open].files;
            const int i = focus() - kFile;
            if (i >= 0 && i < (int) files.size() && files[(size_t) i].fits == -1 && !files[(size_t) i].checking && clock_ - plan_asked_ > 1)
                plan_asked_ = clock_, request_.kind = Request::market_plan, request_.repo = market_.open, request_.file = i;
        }
    }
    // Focus: on something that exists, in view, and the ring on its way there.
    const auto items = layout();
    if (!items.empty() && !find(items, focus()) && !(in_files_ && page_ == Page::discover && items.back().id < kFile)) {
        int to = items[0].id;  // a list that got shorter: its last row; a page seen for the first time: its first row
        for (const auto & i : items) if (i.id >= kRow && i.id < focus() && i.id / kRow == focus() / kRow) to = i.id;
        if (focus() == 0 && page_ != Page::home) for (const auto & i : items) if (i.id == kRow) to = kRow;
        focus() = to;
    }
    auto & s = scroll_[(size_t) page_];
    const Item * it = find(items, focus());
    const Rect v = view();
    if (it && it->scrolls && page_ != Page::chat) {
        const Rect end = items.back().r;
        s.reveal(it->id == items[0].id || it->id == kRow ? 0 : it->r.y - v.y, it->r.y + it->r.h - v.y, v.h, 14, end.y + end.h - v.y + 6);
    }
    if (page_ == Page::chat) s.position.target = std::min(s.position.target, std::max(0.0f, chat_height() - v.h));
    if (settings_.reduced_motion) s.position.snap(s.position.target);
    s.update(dt);
    if (!it && !rail_ && items.empty()) rail_ = true, rail_at_ = section_of(page_);  // nothing to stand on
    if (it || rail_) {
        Rect to = rail_ ? Rect{ kRailX, 164 + 64.0f * (float) rail_at_, kRailW, 56 } : it->r;
        if (!rail_ && it->scrolls) to.y -= s.offset();
        if (!ring_set_ || settings_.reduced_motion) ring_.snap(to), ring_set_ = true;
        ring_.target(to), ring_.update(dt, 26);
    } else {
        ring_set_ = false;  // a list on its way
    }
    cue_ = nullptr;
}

}  // namespace veyra::ui
