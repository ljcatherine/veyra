// What the user can change on the Settings page, kept in
// settings.json in the app's folder. Unknown or missing keys keep their defaults, so
// an old file still loads after a new setting is added.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

namespace veyra {

struct Settings {
    bool        auto_load = false;  // load default_model at launch
    std::string default_model;      // a path from the library, or empty
    uint32_t    ctx_cap   = 524288; // the planner's longest context; "longest_context" in the file
    std::string kv_type   = "auto"; // "auto", "f16", "q8_0" or "q4_0"
    bool        sounds    = true;
    bool        tools     = true;   // file tools in the browser chat, inside the scratch folder
    uint32_t    scratch_limit_gib = 2;  // warn when the scratch folder grows past this
    std::string download_dir = "/data/veyra/models";  // where the market saves models
    bool        kernel_log = false; // debug reports add the kernel log from klogsrv, when it runs
    bool        debug_report_seen = false;  // the first debug report's popup was confirmed
    bool        updates = false;    // ask veyra.liamjc.dev for a newer version
    bool        updates_asked = false;  // the user was asked whether it may
    std::string updates_told;       // the newer version that was announced last

    // The screen.
    bool        startup_animation = true;
    bool        startup_sound = true;
    bool        reduced_motion = false;
    // The chat on the TV, and Veyra's own engine.
    bool        thinking = true;    // the model may think before it answers
    bool        drafts = true;      // guess tokens ahead; the text stays the same, only faster
    // Only in the file:
    bool        muse_on_veyra = true;     // Muse Glimmer on Veyra's own engine; llama.cpp has no room for it
    // What that engine may keep of texts it has read, on the drive. 0, nothing: a text of 100,000 tokens took half a minute
    // to save, and at 1.9 GB the drive fell to about 1 MB/s.
    uint32_t    saved_texts_gib = 0;

    bool operator==(const Settings &) const = default;
};

Settings load_settings(const char * path);
bool     save_settings(const char * path, const Settings & s);

}  // namespace veyra
