// Veyra on the TV: a rail of five sections on the left, a page of the open one beside it, its other pages as tabs next to
// the title, and over them dialogs, a keyboard and the startup.
//   Every page lists what can be focused (layout), says what a button does there (press) and draws itself (draw_*);
//   moving, scrolling, the focus ring and the hints are the same code for all of them. Focus is remembered per page.
//   Cross opens and confirms, Circle goes back, L1/R1 change the section, L2/R2 its page.
// What the user asks for leaves through take_request(); nothing here touches a file, the network or the engine.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "market.hpp"
#include "settings.hpp"
#include "stats.hpp"
#include "screen/chat_view.hpp"
#include "screen/startup.hpp"
#include "screen/theme.hpp"

#include "core/input.hpp"
#include "gfx/backdrop_spec.hpp"
#include "ui/feedback.hpp"
#include "ui/glyphs.hpp"
#include "ui/motion.hpp"

#include <array>
#include <string>
#include <vector>

namespace veyra::ui {

struct Frame {
    hui::gfx::BackdropSpec backdrop;
    DrawList      scene, overlay;
    bool          glass = false;
    std::uint32_t glass_texture = 0;
};

enum class Page { home, chat, history, library, discover, downloads, speed, console, connect, log, settings, about };
constexpr int kPages = 12, kLogLines = 24;
struct Section { const char * name; Icon icon; int first, pages; };  // the pages of a section follow each other
constexpr Section kSections[] = { { "Home", Icon::home, 0, 1 }, { "Chat", Icon::chat, 1, 2 }, { "Models", Icon::models, 3, 3 },
                                  { "System", Icon::system, 6, 4 }, { "Settings", Icon::settings, 10, 2 } };
constexpr int kSectionCount = 5;
constexpr int section_of(Page p) {
    int s = kSectionCount - 1;
    while (kSections[s].first > (int) p) s--;
    return s;
}

struct Request {
    enum Kind { none, load, unload, take_apart, delete_model, settings, clear_scratch, clear_texts, market_search, market_open, market_plan, market_download,
                market_download_unload, download_pause, download_resume, download_remove, storage_hen, storage_app, debug_report,
                chat_send, chat_stop, chat_new, chat_open, chat_delete } kind = none;
    std::string path;          // a model, a market query, a folder, a message or a conversation
    int repo = -1, file = -1;  // a market file, or (repo) a download's index
};

class Ui {
  public:
    explicit Ui(const Fonts & fonts) : f_(fonts) {}

    void set_live(const Live & live) { live_ = live; }
    // Slow work: these lines over everything, and no input until the title is empty again.
    void set_busy(std::string title, std::string text = {}) { busy_title_ = std::move(title), busy_text_ = std::move(text); }
    bool busy() const { return !busy_title_.empty(); }
    void set_debug_note(std::string note) { debug_note_ = std::move(note); }
    // The first start without /data. Over everything until answered with storage_hen or storage_app.
    void ask_storage(std::string title_id, std::string room, std::string firmware);
    void ask_updates();  // once: whether it may look for new versions. Yes or no, the answer is in the settings.
    void set_settings(const Settings & s) { settings_ = s; }
    const Settings & settings() const { return settings_; }
    void set_logs(std::vector<std::string> app, std::vector<std::string> engine);
    void set_market(MarketView v) { market_ = std::move(v); }
    void set_chat(ChatView v) { chat_ = std::move(v); }
    void set_key(std::string key) { key_ = std::move(key); }
    Page page() const { return page_; }
    void go(Page p);
    void start(bool animated) { if (animated) startup_.start(settings_.reduced_motion); }
    bool starting() const { return startup_.running(); }

    void update(const hui::InputFrame & input, float dt, hui::ui::Feedback & feedback);
    void draw(Frame & frame) const;
    Request take_request() { Request r = std::move(request_); request_ = {}; return r; }

  private:
    // Something that can be focused. Rows of lists have ids from kRow up.
    struct Item { int id; Rect r; bool scrolls = true; };
    static constexpr int kRow = 1000, kFile = 2000;
    struct Dialog {
        std::string title, body, note, yes, no, third;
        Request on_yes, on_third;
        int  on_no = 0;           // 1: storage_app
        bool open = false, seen = false, klog = false, updates = false, code = false;  // code: the QR code of star_code.hpp
    };
    struct Keyboard { bool open = false, shift = false, symbols = false, search = false; int row = 1, col = 4; std::string text; size_t at = 0; };
    struct Line { enum Kind { text, head, code, gap, quiet } kind; std::string s; };
    struct Laid { size_t size = 0; bool done = false; std::vector<Line> lines; float h = 0; };

    std::vector<Item> layout() const;
    Rect view() const;                        // where a page's scrolling part shows
    const Item * find(const std::vector<Item> & items, int id) const;
    void move(hui::Direction d, bool repeat);
    void press(int id, hui::Action a);
    void go_section(int s) { go(last_[(size_t) s]); }
    void ask_report();
    void scroll_log(int lines) { log_up_ = std::clamp(log_up_ + lines, 0, std::max(0, (int) log_view().size() - kLogLines)); }
    void refuse() { cue_->play(hui::audio::Cue::error, 1, 0, 0.6f), refusal_.trigger(); }
    void ask(Dialog d) { dialog_ = std::move(d), dialog_.open = true, cue_->play(hui::audio::Cue::modal_open); }
    void type(const hui::InputFrame & in);
    void write(bool search);
    void step(int row, int by, bool repeat);
    void start_download(const std::string & dir);
    int & focus() { return focus_[(size_t) page_]; }
    int focus() const { return focus_[(size_t) page_]; }
    bool serving() const { return live_.state == ServerState::ready || live_.state == ServerState::generating; }
    const ModelRow * model(int id) const;
    std::vector<std::string> log_view() const;
    const Laid & laid(size_t message) const;
    float chat_height() const;

    void draw_rail(DrawList & l) const;
    void draw_header(DrawList & l) const;
    void draw_hints(DrawList & l) const;
    void draw_home(DrawList & l) const;
    void draw_chat(DrawList & l) const;
    void draw_history(DrawList & l) const;
    void draw_library(DrawList & l) const;
    void draw_discover(DrawList & l) const;
    void draw_downloads(DrawList & l) const;
    void draw_speed(DrawList & l) const;
    void draw_console(DrawList & l) const;
    void draw_connect(DrawList & l) const;
    void draw_log(DrawList & l) const;
    void draw_settings(DrawList & l) const;
    void draw_about(DrawList & l) const;
    void draw_dialog(DrawList & l, std::uint32_t glass) const;
    void draw_keyboard(DrawList & l, std::uint32_t glass) const;
    void draw_busy(DrawList & l, std::uint32_t glass) const;
    // Pieces the pages share.
    void chart(DrawList & l, const std::vector<float> & v, const Rect & g, float top, Color c) const;
    void bars(DrawList & l, const std::vector<float> & v, const Rect & g, Color c) const;
    void figure(DrawList & l, const Rect & r, const char * name, const std::string & value, const char * unit, const std::string & note) const;
    void empty(DrawList & l, Icon i, const char * title, const char * text) const;
    void pill(DrawList & l, float right, float y, const std::string & s, Color c) const;

    const Fonts & f_;
    Live        live_;
    Settings    settings_;
    MarketView  market_;
    ChatView    chat_;
    Request     request_;
    Startup     startup_;
    Dialog      dialog_;
    Keyboard    keys_;
    std::string busy_title_, busy_text_, key_;
    std::string debug_note_ = "The logs, settings and state of this console in one file";
    std::vector<std::string> app_log_, engine_log_;

    Page  page_ = Page::home;
    bool  rail_ = false;                      // the focus is on the rail
    int   rail_at_ = 0;
    std::array<int, kPages> focus_{};
    std::array<hui::ui::Scroller, kPages> scroll_{};
    hui::ui::SpringRect ring_;
    bool  ring_set_ = false;
    hui::ui::Pulse refusal_;
    float clock_ = 0, page_age_ = 1, plan_asked_ = -9;
    std::array<Page, kSectionCount> last_{ Page::home, Page::chat, Page::library, Page::speed, Page::settings };  // open in each section
    int   chip_ = 0, log_up_ = 0;
    bool  in_files_ = false, searched_ = false, key_shown_ = false, log_engine_ = false, log_errors_ = false;
    hui::ui::Feedback * cue_ = nullptr;       // the frame's, while update() runs
    mutable std::vector<Laid> laid_;
    mutable std::string laid_for_;
};

}  // namespace veyra::ui
