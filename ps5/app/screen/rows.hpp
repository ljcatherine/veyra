// What behaviour (app_ui.cpp) and looks (screens.cpp) share: the settings' rows, the ids of fixed things, the keyboard.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "settings.hpp"
#include "stats.hpp"

#include <string>
#include <vector>

namespace veyra::ui {

enum class Set { auto_load, default_model, ctx_cap, kv_type, download_dir, thinking, tools, scratch_limit, clear_scratch, drafts, kept_texts, clear_texts,
                 startup_animation, startup_sound, sounds, reduced_motion, updates, kernel_log };
struct SettingRow { const char * group; Set id; const char * name, * help; };  // group: the heading above the row, or ""
const std::vector<SettingRow> & setting_rows();
bool * setting_switch(Settings & s, Set id);  // a switch's value, or null
struct Choice { std::vector<std::string> names, values; int at = -1; std::string now; };
Choice setting_choice(const Settings & s, Set id, const Live & live);

enum { kHomeSpeed = 1, kHomeMemory, kHomeLoad, kHomeChat, kHomeModel, kHomeConnect };

constexpr int kChips = 9;
constexpr const char * kChipNames[kChips] = { "Popular", "Qwen4", "Muse Glimmer", "Qwen", "Gemma", "Llama", "Mistral", "Phi", "Granite" };

const char * keyboard_row(int row, bool symbols);  // rows 0..3, ten keys each
// The keys of the last row by column: 0 shift, 1 signs, 2 space, 3 delete, 4 done.
constexpr int keyboard_key(int col) { return col < 2 ? 0 : col < 4 ? 1 : col < 7 ? 2 : col < 8 ? 3 : 4; }

int log_level(const std::string & line);  // 2 error, 1 warning, 0 neither

}  // namespace veyra::ui
