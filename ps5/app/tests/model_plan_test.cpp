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
    assert(table == (dir / "Toy-ngram-Q8_0").string());

    veyra::ModelInfo m = veyra::read_model_info(pack);
    assert(m.ok && m.pack && m.file_name == "Toy-35B-Q3" && m.resident_bytes == 4096 && m.file_bytes == 5120 && m.n_kv_layers() == 12);
    assert(!veyra::read_model_info((dir / "plain.gguf").string()).pack);
    m.resident_bytes = 3ull << 30, m.file_bytes = 14ull << 30;  // the sizes of a real one
    m.n_ctx_train = 1048576;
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
    m.arch = "llama";
    assert(!veyra::plan_pack(m, 11.4, 65536, nullptr, true, table).fits);
    fs::remove_all(dir);
}

int main(int argc, char ** argv) {
    test_packs();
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
