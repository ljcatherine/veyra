// The planner against packs made here, and against real GGUF files if a folder of them is given:
//   ps5/app/tests/run.sh, or build/model_plan_test models
// The files' plans are checked with the budget the console reported (11.38 GiB free) and the configurations measured there.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "model_plan.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

template <typename T> static void put(std::string & to, T value) { to.append((const char *) &value, sizeof(value)); }
static void put(std::string & to, const std::string & text) { put(to, (uint64_t) text.size()), to += text; }

// The header of a GGUF file without tensors.
static void write_gguf(const fs::path & path, const std::string & arch, size_t bytes) {
    const std::pair<const char *, uint32_t> values[] = {
        { "block_count", 48 }, { "attention.head_count", 16 }, { "attention.head_count_kv", 2 }, { "embedding_length", 2048 },
        { "attention.key_length", 128 }, { "attention.value_length", 128 }, { "full_attention_interval", 4 }, { "context_length", 262144 },
    };
    std::string out = "GGUF";
    put(out, (uint32_t) 3), put(out, (uint64_t) 0), put(out, (uint64_t) (1 + std::size(values)));
    put(out, std::string("general.architecture")), put(out, (uint32_t) 8), put(out, arch);
    for (const auto & [key, value] : values) put(out, arch + "." + key), put(out, (uint32_t) 4), put(out, value);
    out.resize(std::max(bytes, out.size()));
    std::ofstream(path, std::ios::binary) << out;
}

static void test_packs() {
    char folder[] = "/tmp/veyra-plan-XXXXXX";
    assert(mkdtemp(folder));
    const fs::path dir = folder;
    fs::create_directories(dir / "Toy-35B-Q3-experts");
    write_gguf(dir / "Toy-35B-Q3-experts" / "model.gguf", "qwen4exp", 4096);
    std::ofstream(dir / "Toy-35B-Q3-experts" / "part-000") << std::string(1000, 'x');
    std::ofstream(dir / "Toy-35B-Q3-experts" / "part-001") << std::string(24, 'x');
    fs::create_directories(dir / "not-a-pack");
    write_gguf(dir / "not-a-pack" / "model.gguf", "qwen4exp", 0);
    fs::create_directories(dir / "half-a-pack");
    std::ofstream(dir / "half-a-pack" / "part-000") << 'x';
    write_gguf(dir / "plain.gguf", "llama", 0);
    write_gguf(dir / "mmproj-plain.gguf", "clip", 0);
    write_gguf(dir / "big-00001-of-00002.gguf", "llama", 0);
    write_gguf(dir / "big-00002-of-00002.gguf", "llama", 0);

    const auto found = veyra::find_models({ folder, "/nonexistent" });
    assert(found.size() == 3);
    const std::string pack = (dir / "Toy-35B-Q3-experts" / "model.gguf").string();
    assert(std::find(found.begin(), found.end(), pack) != found.end());
    assert(veyra::model_name(pack) == "Toy-35B-Q3" && veyra::model_name("/a/plain.gguf") == "plain");
    assert(veyra::find_table({ folder }).empty());
    fs::create_directories(dir / "Toy-ngram-Q8_0");
    std::ofstream(dir / "Toy-ngram-Q8_0" / "part-000") << 'x';
    const std::string table = veyra::find_table({ folder });
    assert(table == (dir / "Toy-ngram-Q8_0").string() && veyra::find_table({ folder }, pack) == table);
    // A table of its own goes before any other.
    fs::create_directories(dir / "Toy-35B-Q3-ngram");
    std::ofstream(dir / "Toy-35B-Q3-ngram" / "part-000") << 'x';
    assert(veyra::find_table({ folder }, pack) == (dir / "Toy-35B-Q3-ngram").string());
    fs::remove_all(dir / "Toy-35B-Q3-ngram");

    veyra::ModelInfo m = veyra::read_model_info(pack);
    assert(m.ok && m.pack && m.file_name == "Toy-35B-Q3" && m.resident_bytes == 4096 && m.file_bytes == 5120 && m.n_kv_layers() == 12);
    assert(!veyra::read_model_info((dir / "plain.gguf").string()).pack);
    m.resident_bytes = 3ull << 30, m.file_bytes = 14ull << 30;  // the sizes of a real one
    m.n_ctx_train = 1048576;
    const auto without = veyra::plan_pack(m, 11.4, 524288, nullptr, true, table);  // no layer for drafts
    assert(without.fits && !std::count(without.args.begin(), without.args.end(), "--mtp"));
    m.n_draft = 1;
    const veyra::Plan p = veyra::plan_pack(m, 11.4, 524288, nullptr, true, table);
    assert(p.fits && p.ctx == 524288 && p.kv_gib < 0.5 && p.total_gib <= 11.4 + 1e-9 && p.total_gib > 11.3);
    const auto has = [&](const char * name, const char * value) {
        const auto at = std::find(p.args.begin(), p.args.end(), name);
        return at != p.args.end() && at + 1 != p.args.end() && *(at + 1) == value;
    };
    assert(has("-m", pack.c_str()) && has("--ctx", "524288") && has("-ctk", "q8_0") && has("-ctv", "q4_0") && has("--mtp-draft", "4"));
    const auto plain = veyra::plan_pack(m, 11.4, 8192, "f16", false, table);
    assert(plain.ctx == 8192 && std::count(plain.args.begin(), plain.args.end(), "f16") == 2 && !std::count(plain.args.begin(), plain.args.end(), "--mtp"));
    assert(!veyra::plan_pack(m, 4.5, 65536, nullptr, true, table).fits);  // no room for experts
    assert(!veyra::plan_pack(m, 11.4, 65536, nullptr, true, "").fits);    // no table
    // Three that were measured with 32k tokens of room: 59, 68 and 101 tokens a second, the mean of prose, code and tool calls.
    const auto speed = [&](uint64_t rest, uint64_t embeddings, double experts, bool drafts) {
        m.resident_bytes = rest, m.embedding_bytes = embeddings, m.file_bytes = rest + embeddings + (uint64_t) (experts * (1 << 30));
        return veyra::plan_pack(m, 12.04, 65536, nullptr, drafts, table).speed;
    };
    const double ud = speed(2585235456, 286064640, 13.63, true), gsq = speed(2975977472, 1017118720, 11.70, true);
    assert(ud > 59 * 0.9 && ud < 59 * 1.1 && gsq > 68 * 0.9 && gsq < 68 * 1.1);
    assert(speed(2585235456, 286064640, 13.63, false) < ud * 0.8 && speed(2145386496, 286064640, 9.09, true) > 101 * 0.9);
    m.arch = "llama";
    assert(!veyra::plan_pack(m, 11.4, 65536, nullptr, true, table).fits && veyra::plan_pack(m, 11.4, 65536, nullptr, true, table).speed == 0);
    fs::remove_all(dir);
}

// Muse as its files are, but for the sizes: its metadata, and a table of tensors with the embeddings in the middle.
static void write_muse(const fs::path & path, const std::string & arch, uint32_t width, size_t cut = 0) {
    const std::pair<const char *, uint32_t> values[] = {
        { "block_count", 52 }, { "attention.head_count", 32 }, { "attention.head_count_kv", 2 }, { "embedding_length", width },
        { "attention.key_length", 128 }, { "attention.value_length", 128 }, { "context_length", 1048576 },
    };
    const std::pair<const char *, uint64_t> tensors[] = { { "output.weight", 0 }, { "blk.0.attn_gate.weight", 3000 }, { "token_embd.weight", 1000 } };
    std::string out = "GGUF";
    put(out, (uint32_t) 3), put(out, (uint64_t) std::size(tensors)), put(out, (uint64_t) (2 + std::size(values)));
    put(out, std::string("general.architecture")), put(out, (uint32_t) 8), put(out, arch);
    for (const auto & [key, value] : values) put(out, arch + "." + key), put(out, (uint32_t) 4), put(out, value);
    put(out, arch + ".attention.sliding_window_pattern"), put(out, (uint32_t) 9), put(out, (uint32_t) 7), put(out, (uint64_t) 52);
    for (int i = 0; i < 52; i++) out += (char) (i % 4 != 3);
    for (const auto & [name, start] : tensors) {
        put(out, std::string(name)), put(out, (uint32_t) 2), put(out, (uint64_t) 6656), put(out, (uint64_t) 4), put(out, (uint32_t) 30), put(out, start);
    }
    out.resize(cut ? out.size() - cut : 10000);
    std::ofstream(path, std::ios::binary) << out;
}

static void test_muse() {
    char folder[] = "/tmp/veyra-plan-XXXXXX";
    assert(mkdtemp(folder));
    const fs::path dir = folder;
    const std::string path = (dir / "Muse-Glimmer-1.5-30B-IQ3.gguf").string();
    write_muse(path, "muse-glimmer", 6656);
    veyra::ModelInfo m = veyra::read_model_info(path);
    assert(m.ok && m.n_layer == 52 && m.file_bytes == 10000 && m.resident_bytes == 8000 && m.drafter.empty());
    // The start of a file on a model host: cut off inside the table, the embeddings count as if they were in memory.
    write_muse(dir / "cut.gguf", "muse-glimmer", 6656, 70);
    m = veyra::read_model_info((dir / "cut.gguf").string());
    assert(m.ok && m.resident_bytes == m.file_bytes);
    fs::remove(dir / "cut.gguf");
    // Its drafter, and not Qwen4's or a file that only has the name.
    write_muse(dir / "Another-DFlash2.gguf", "dflash", 2048);
    write_gguf(dir / "a-draft.gguf", "llama", 0);
    assert(veyra::find_drafter(path).empty());
    write_muse(dir / "Muse-Glimmer-1.5-30B-assistant-Q2_0.gguf", "dflash", 6656);
    m = veyra::read_model_info(path);
    assert(m.drafter == (dir / "Muse-Glimmer-1.5-30B-assistant-Q2_0.gguf").string() && m.drafter_bytes == 10000);
    fs::remove_all(dir);

    assert(veyra::runs_on_veyra(m, true) && !veyra::runs_on_veyra(m, false));
    m.arch = "llama";
    assert(!veyra::runs_on_veyra(m, true));
    m.arch = "muse-glimmer";

    // The sizes of the GSQ-RCO files (IQ3_XXS, IQ2_S), of UD-IQ3_XXS and of the drafter, in MiB, and what the app has free.
    const auto sized = [&](double held, double left) { m.resident_bytes = (uint64_t) (held * 1048576), m.file_bytes = (uint64_t) ((held + left) * 1048576); };
    m.drafter_bytes = 569ull << 20;
    const double budget = 12.07;
    const auto has = [](const veyra::Plan & p, const char * name, const std::string & value) {
        const auto at = std::find(p.args.begin(), p.args.end(), name);
        return at != p.args.end() && at + 1 != p.args.end() && *(at + 1) == value;
    };
    // Rows of 256 values in 13 layers: 272 bytes in q8_0, 144 in q4_0.
    const auto cache = [](uint32_t ctx, int k, int v) { return 13.0 * (k + v) * ctx / (1 << 30); };
    sized(9478, 2565);
    veyra::Plan p = veyra::plan_muse(m, budget, 524288, nullptr, true);
    std::printf("muse, IQ3_XXS: %s\n", p.why.c_str());
    // 512k with 4-bit keys, which 8-bit ones would not leave room for.
    assert(p.fits && p.ctx == 524288 && p.weights_gib + p.reserve_gib + cache(p.ctx, 144, 144) <= budget && p.weights_gib + p.reserve_gib + cache(p.ctx, 272, 144) > budget);
    assert(has(p, "-ctk", "q4_0") && has(p, "-ctv", "q4_0") && has(p, "--ctx", std::to_string(p.ctx)) && has(p, "--mtp", m.drafter) && has(p, "--mtp-draft", "4"));
    assert(p.why.find("Drafts up to about") != std::string::npos);
    // Loading takes the first 32k of the cache and the drafter; that is what the progress bar counts to.
    assert(p.total_gib <= budget && p.kv_gib < 0.2 && p.total_gib > p.weights_gib + 0.55 + p.kv_gib);
    // Another type if the settings say so: less context.
    p = veyra::plan_muse(m, budget, 524288, "q8_0", true);
    std::printf("muse, IQ3_XXS, q8_0: %s\n", p.why.c_str());
    assert(p.fits && p.ctx < 524288 && has(p, "-ctk", "q8_0") && has(p, "-ctv", "q8_0"));
    p = veyra::plan_muse(m, budget, 131072, nullptr, true);  // the settings' longest context
    assert(p.ctx == 131072 && has(p, "-ctk", "q8_0") && p.why.find("Drafts up to") == std::string::npos);
    p = veyra::plan_muse(m, budget, 524288, nullptr, false);
    assert(p.fits && !std::count(p.args.begin(), p.args.end(), "--mtp"));
    sized(8694, 2565);
    p = veyra::plan_muse(m, budget, 524288, nullptr, true);
    std::printf("muse, IQ2_S: %s\n", p.why.c_str());
    assert(p.fits && p.ctx == 524288 && has(p, "-ctk", "q8_0"));
    m.mmproj = "/m/mmproj.gguf", m.mmproj_bytes = 1ull << 30;  // read from the drive when a picture comes
    assert(has(veyra::plan_muse(m, budget, 262144, nullptr, true), "--vision", m.mmproj) && veyra::plan_muse(m, budget, 262144, nullptr, true).ctx == 262144);
    m.mmproj.clear();
    // Too little memory for the drafter, then for anything.
    sized(11200, 700);
    p = veyra::plan_muse(m, budget, 524288, nullptr, true);
    std::printf("muse, 11200 MiB: %s\n", p.why.c_str());
    assert(p.fits && p.ctx > 65536 && has(p, "-ctk", "q4_0") && !std::count(p.args.begin(), p.args.end(), "--mtp") && p.why.find("No room for drafts") != std::string::npos);
    sized(11795, 721);
    p = veyra::plan_muse(m, budget, 524288, nullptr, true);
    std::printf("muse, UD-IQ3_XXS: %s\n", p.why.c_str());
    assert(!p.fits && p.args.empty());

    assert(veyra::kept_texts_mib(16, 0, 0) == 16384 && veyra::kept_texts_mib(16, 100, 0) == 16384 && veyra::kept_texts_mib(16, 40, 0) == 10240);
    assert(veyra::kept_texts_mib(16, 30, 10) == 10240 && veyra::kept_texts_mib(16, 8, 1) == 0 && veyra::kept_texts_mib(0, 500, 16) == 0);
}

int main(int argc, char ** argv) {
    test_packs();
    test_muse();
    const std::string dir = argc > 1 ? argv[1] : "";
    const double budget = 11.38;
    bool saw_q2k = false, saw_iq2xxs = false, saw_bonsai = false;
    for (const auto & path : veyra::find_models({ dir })) {
        const veyra::ModelInfo m = veyra::read_model_info(path);
        assert(m.ok);
        const veyra::Plan p = veyra::plan_model(m, budget);
        const veyra::Preset * pre = veyra::find_preset(m);
        std::printf("%-34s %s L%u kvL%u kvh%u k%u v%u state %.0f MiB | %s | %s\n", m.file_name.c_str(),
                    m.arch.c_str(), m.n_layer, m.n_kv_layers(), m.n_head_kv, m.key_length, m.value_length,
                    m.state_bytes / 1048576.0, p.why.c_str(), pre ? pre->label : "-");
        if (m.arch == "qwen35") {
            // Qwen 3.8 27B: 16 of 64 layers keep a KV cache, 4 heads of 256.
            assert(m.n_layer == 64 && m.n_kv_layers() == 16 && m.n_head_kv == 4 && m.key_length == 256);
            assert(kv_bytes_per_token(m, "f16") == 65536.0);
            assert(m.state_bytes > 140.0 * 1048576 && m.state_bytes < 170.0 * 1048576);
            const bool bonsai = std::string(pre ? pre->label : "") == "Ternary Bonsai 2";
            assert(pre && (bonsai || std::string(pre->label) == "Qwen 3.8"));
            if (bonsai) {
                // 7.10 GiB of ternary weights: 64k with a q8_0 cache at the default cap,
                // and 128k or more when the setting allows it.
                assert(p.fits && p.ctx == 65536 && p.kv_type == "q8_0");
                assert(veyra::plan_model(m, budget, 262144).ctx >= 131072);
                saw_bonsai = true;
            }
        }
        if (m.file_name.find("UD-Q2_K_XL") != std::string::npos) {
            // Ran on the console: 64k with a q4_0 cache.
            assert(p.fits && p.ctx == 65536 && p.kv_type == "q4_0");
            saw_q2k = true;
        }
        if (m.file_name.find("UD-IQ2_XXS") != std::string::npos) {
            // 4k at f16 ran; 64k needs at most q8_0 at this size.
            assert(p.fits && p.ctx == 65536 && p.kv_type == "q8_0");
            saw_iq2xxs = true;
        }
    }
    if (dir.empty()) std::puts("model_plan: no folder of models given, only made-up packs checked");
    else if (!saw_q2k || !saw_iq2xxs || !saw_bonsai) std::puts("model_plan: some of the measured models are not in the folder; their checks were skipped");
    // Nothing fits in too little memory.
    veyra::ModelInfo big;
    big.ok = true; big.file_bytes = 20ull << 30; big.n_layer = 32; big.n_head_kv = 8;
    big.key_length = big.value_length = 128;
    assert(!veyra::plan_model(big, budget).fits);
    std::puts("model_plan: OK");
}
