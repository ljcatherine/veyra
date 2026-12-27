// Model plans for the app: what is in a GGUF, and the llama-server
// arguments that fit it on the console's GPU.
//
// A plan picks the longest context and the best KV cache type that fit the
// device memory left after the weights, from the model's own metadata (only
// attention layers keep a KV cache; hybrid models such as Qwen 3.5/3.8 keep
// one in four, and their recurrent layers a fixed state). Known models add
// their recommended sampling from the preset table.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace veyra {

struct ModelInfo {
    std::string path;
    std::string file_name;
    std::string name;   // general.name, or the file name
    std::string arch;   // general.architecture
    uint64_t    file_bytes      = 0;
    std::optional<uint32_t> file_type; // canonical general.file_type, never inferred from name
    uint32_t    n_layer         = 0;
    uint32_t    n_head_kv       = 0;
    uint32_t    n_embd          = 0;
    uint32_t    key_length      = 0;   // per KV head
    uint32_t    value_length    = 0;
    uint32_t    full_attn_every = 1;   // 1: every layer is attention
    uint32_t    n_ctx_train     = 0;
    uint32_t    n_expert        = 0;   // 0: dense
    uint32_t    n_draft         = 0;   // its own layers for drafts
    bool        pack            = false; // a model taken apart (engine/src/vy_pack.h): model.gguf without the experts, which are beside it
    bool        whole() const { return !pack && arch == "qwen4exp"; }  // has to be taken apart first
    uint64_t    resident_bytes  = 0;   // of a pack: model.gguf alone, always in memory. Of a Muse: the file without its embeddings
    uint64_t    embedding_bytes = 0;   // of a pack: its token embeddings, which are in both parts and never in memory
    uint64_t    state_bytes     = 0;   // recurrent state, all layers (f32)
    std::string mmproj;                // a vision projector beside the model, or empty
    uint64_t    mmproj_bytes    = 0;
    std::string drafter;               // for a Muse, its DFlash drafter beside it, or empty
    uint64_t    drafter_bytes   = 0;
    bool        ok              = false;
    std::string error;

    uint32_t n_kv_layers() const { return full_attn_every > 1 ? n_layer / full_attn_every : n_layer; }
};

// Reads the metadata of a GGUF file (not its tensors).
// The same from the first bytes of a GGUF file (a range request to a model
// host), with the whole file's size: enough to plan before downloading.
// Fetch enough to hold the metadata (16 MiB covers large vocabularies).
ModelInfo read_model_header(const std::string & name, const std::string & head, uint64_t file_bytes);

// The vision projector ("mmproj") beside a model, or empty.
std::string find_mmproj(const std::string & model_path);

// The drafter of a Muse: a .gguf in the same folder with "dflash", "draft" or "assistant" in its name that is one, or empty.
std::string find_drafter(const std::string & model_path);

ModelInfo read_model_info(const std::string & path);

// Bytes of KV cache per token of context, for a cache type ("f16", "q8_0", "q4_0").
double kv_bytes_per_token(const ModelInfo & m, const std::string & type);

struct Preset {
    const char * match;      // case-insensitive substring of the file or model name
    const char * label;      // what the UI calls it
    const char * note;       // one line about it on a PS5
    std::vector<std::string> args;   // sampling and template arguments
    uint32_t     max_ctx = 0;        // 0: the planner decides
};

const std::vector<Preset> & presets();
const Preset * find_preset(const ModelInfo & m);

struct Plan {
    bool        fits = false;
    uint32_t    ctx  = 0;
    std::string kv_type;      // cache type for K and V
    double      weights_gib  = 0;
    double      kv_gib       = 0;
    double      state_gib    = 0;
    double      reserve_gib  = 0;   // compute buffers and the CPU side
    double      total_gib    = 0;
    double      speed        = 0;   // tokens a second to expect in a chat, 0 if nobody knows
    std::string why;          // one line for the UI
    std::vector<std::string> args;  // full llama-server arguments
};

// budget_gib: device memory free before loading (the app reads it from ggml).
// kv_force: one cache type ("f16", "q8_0", "q4_0") instead of the best that fits.
Plan plan_model(const ModelInfo & m, double budget_gib, uint32_t ctx_cap = 65536, const char * kv_force = nullptr);

// The plan for a pack on Veyra's own engine. The experts take the memory that is left, so there is no size that does not
// fit, only one that leaves too few of them in memory. table: the n-gram table of a Qwen4, from find_table, or empty.
Plan plan_pack(const ModelInfo & m, double budget_gib, uint32_t ctx_cap, const char * kv_force, bool drafts, const std::string & table);

// The plan for Muse Glimmer on Veyra's own engine, whose cache grows with the text (VEYRA_MUSE_CACHE=pieces). Only 13 of
// its 52 layers keep the whole text, so the longest context is far longer than plan_model finds. A text that needs the
// drafter's memory goes on without drafts, so the drafter does not shorten the context.
Plan plan_muse(const ModelInfo & m, double budget_gib, uint32_t ctx_cap, const char * kv_force, bool drafts);

// Which engine a model runs on: packs on Veyra's own, Muse too if the settings say so, all others on llama.cpp.
bool runs_on_veyra(const ModelInfo & m, bool muse);

// MiB of the drive for texts the engine has read, so that it need not read them again: what the settings allow, but never
// more than a quarter of what is free without them (free_gib, 0 if unknown; they take kept_gib now), and nothing if that is
// less than one long text needs.
uint32_t kept_texts_mib(uint32_t wish_gib, double free_gib, double kept_gib);

// Whether this path is the model.gguf of a pack, and the name to show for a model: the file's, or a pack's folder's.
bool is_pack(const std::string & path);
std::string model_name(const std::string & path);
// The n-gram table for a pack: the folder NAME-ngram beside the folder NAME or NAME-experts, else the first in the given
// folders or one below them (a file or a folder with "ngram" in its name), or empty.
std::string find_table(const std::vector<std::string> & dirs, const std::string & pack = {});

// Every .gguf in the given folders, sorted by name, and the packs one folder
// below them. Split files are listed by their first part only.
std::vector<std::string> find_models(const std::vector<std::string> & dirs);

}  // namespace veyra
