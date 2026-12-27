// SPDX-License-Identifier: GPL-3.0-or-later
#include "settings.hpp"

#include <nlohmann/json.hpp>

#include <fstream>

namespace veyra {

Settings load_settings(const char * path) {
    Settings      s;
    std::ifstream in(path);
    if (!in) {
        return s;
    }
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_object()) {
        return s;
    }
    s.auto_load     = j.value("auto_load", s.auto_load);
    s.default_model = j.value("default_model", s.default_model);
    // Older files say ctx_cap, and 65536 when nobody had chosen.
    const uint32_t old = j.value("ctx_cap", 65536u);
    s.ctx_cap       = j.value("longest_context", old == 65536 ? s.ctx_cap : old);
    s.kv_type       = j.value("kv_type", s.kv_type);
    s.sounds        = j.value("sounds", s.sounds);
    s.tools         = j.value("tools", s.tools);
    s.scratch_limit_gib = j.value("scratch_limit_gib", s.scratch_limit_gib);
    s.download_dir  = j.value("download_dir", s.download_dir);
    s.kernel_log    = j.value("kernel_log", s.kernel_log);
    s.debug_report_seen = j.value("debug_report_seen", s.debug_report_seen);
    s.updates       = j.value("updates", s.updates);
    s.updates_asked = j.value("updates_asked", s.updates_asked);
    s.startup_animation = j.value("startup_animation", s.startup_animation);
    s.startup_sound  = j.value("startup_sound", s.startup_sound);
    s.reduced_motion = j.value("reduced_motion", s.reduced_motion);
    s.thinking       = j.value("thinking", s.thinking);
    s.drafts         = j.value("drafts", s.drafts);
    s.muse_on_veyra  = j.value("muse_on_veyra", s.muse_on_veyra);
    s.saved_texts_gib = j.value("saved_texts_gib", s.saved_texts_gib);
    return s;
}

bool save_settings(const char * path, const Settings & s) {
    const nlohmann::json j = {
        { "auto_load", s.auto_load }, { "default_model", s.default_model }, { "longest_context", s.ctx_cap },
        { "kv_type", s.kv_type },     { "sounds", s.sounds },       { "tools", s.tools },
        { "scratch_limit_gib", s.scratch_limit_gib }, { "download_dir", s.download_dir },
        { "kernel_log", s.kernel_log }, { "debug_report_seen", s.debug_report_seen },
        { "updates", s.updates }, { "updates_asked", s.updates_asked },
        { "startup_animation", s.startup_animation }, { "startup_sound", s.startup_sound },
        { "reduced_motion", s.reduced_motion }, { "thinking", s.thinking }, { "drafts", s.drafts },
        { "muse_on_veyra", s.muse_on_veyra }, { "saved_texts_gib", s.saved_texts_gib },
    };
    std::ofstream out(path);
    out << j.dump(2) << "\n";
    return (bool) out;
}

}  // namespace veyra
