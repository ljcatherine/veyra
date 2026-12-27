// SPDX-License-Identifier: GPL-3.0-or-later
#include "settings.hpp"

#include "json_pick.hpp"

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
    s.auto_load     = pick(j, "auto_load", s.auto_load);
    s.default_model = pick(j, "default_model", s.default_model);
    // Older files say ctx_cap, and 65536 when nobody had chosen.
    const uint32_t old = pick<uint32_t>(j, "ctx_cap", 65536);
    s.ctx_cap       = pick(j, "longest_context", old == 65536 ? s.ctx_cap : old);
    s.kv_type       = pick(j, "kv_type", s.kv_type);
    s.sounds        = pick(j, "sounds", s.sounds);
    s.tools         = pick(j, "tools", s.tools);
    s.scratch_limit_gib = pick(j, "scratch_limit_gib", s.scratch_limit_gib);
    s.download_dir  = pick(j, "download_dir", s.download_dir);
    s.kernel_log    = pick(j, "kernel_log", s.kernel_log);
    s.debug_report_seen = pick(j, "debug_report_seen", s.debug_report_seen);
    s.updates       = pick(j, "updates", s.updates);
    s.updates_asked = pick(j, "updates_asked", s.updates_asked);
    s.updates_told  = pick(j, "updates_told", s.updates_told);
    s.startup_animation = pick(j, "startup_animation", s.startup_animation);
    s.startup_sound  = pick(j, "startup_sound", s.startup_sound);
    s.reduced_motion = pick(j, "reduced_motion", s.reduced_motion);
    s.thinking       = pick(j, "thinking", s.thinking);
    s.drafts         = pick(j, "drafts", s.drafts);
    s.muse_on_veyra  = pick(j, "muse_on_veyra", s.muse_on_veyra);
    // Up to 1.2 it was saved_texts_gib, for Muse alone and 0 unless someone had changed the file.
    const uint32_t texts = pick<uint32_t>(j, "saved_texts_gib", 0);
    s.kept_texts_gib = pick(j, "kept_texts_gib", texts ? texts : s.kept_texts_gib);
    return s;
}

bool save_settings(const char * path, const Settings & s) {
    const nlohmann::json j = {
        { "auto_load", s.auto_load }, { "default_model", s.default_model }, { "longest_context", s.ctx_cap },
        { "kv_type", s.kv_type },     { "sounds", s.sounds },       { "tools", s.tools },
        { "scratch_limit_gib", s.scratch_limit_gib }, { "download_dir", s.download_dir },
        { "kernel_log", s.kernel_log }, { "debug_report_seen", s.debug_report_seen },
        { "updates", s.updates }, { "updates_asked", s.updates_asked }, { "updates_told", s.updates_told },
        { "startup_animation", s.startup_animation }, { "startup_sound", s.startup_sound },
        { "reduced_motion", s.reduced_motion }, { "thinking", s.thinking }, { "drafts", s.drafts },
        { "muse_on_veyra", s.muse_on_veyra }, { "kept_texts_gib", s.kept_texts_gib },
    };
    std::ofstream out(path);
    out << j.dump(2) << "\n";
    return (bool) out;
}

}  // namespace veyra
