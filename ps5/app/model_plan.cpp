// SPDX-License-Identifier: GPL-3.0-or-later
#include "model_plan.hpp"

extern "C" {
#include "vy_experts.h"
}

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace veyra {

namespace {

constexpr double kGiB = 1073741824.0;

// GGUF metadata value types.
enum : uint32_t { U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

// A GGUF header from a file, or from memory (the start of a remote file);
// the PS5's libc has no fmemopen.
struct Reader {
    FILE *       f   = nullptr;
    const char * mem = nullptr;
    size_t       size = 0, pos = 0;
    bool         bad = false;

    size_t read(void * out, size_t n) {
        if (f) {
            return std::fread(out, 1, n, f);
        }
        const size_t k = pos + n <= size ? n : 0;
        std::memcpy(out, mem + pos, k);
        pos += k;
        return k;
    }
    template <typename T> T get() {
        T v{};
        if (read(&v, sizeof(v)) != sizeof(v)) {
            bad = true;
        }
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (bad || n > (1u << 24)) {
            bad = true;
            return {};
        }
        std::string s(n, '\0');
        if (n && read(s.data(), n) != n) {
            bad = true;
        }
        return s;
    }
    void skip(uint64_t n) {
        // A vocabulary is 100,000s of short strings, and every fseek() drops the buffer: 3 s a model on a PS5.
        char passed[4096];
        for (; f && n && n <= 65536; n -= std::min<uint64_t>(n, sizeof(passed))) {
            if (const size_t k = std::min<uint64_t>(n, sizeof(passed)); std::fread(passed, 1, k, f) != k) {
                bad = true;
                return;
            }
        }
        if (n == 0) {
            return;
        }
        if (f ? std::fseek(f, (long) n, SEEK_CUR) != 0 : pos + n > size) {
            bad = true;
        }
        pos += f ? 0 : n;
    }
};

uint64_t scalar_size(uint32_t t) {
    switch (t) {
        case U8: case I8: case BOOL: return 1;
        case U16: case I16: return 2;
        case U32: case I32: case F32: return 4;
        case U64: case I64: case F64: return 8;
        default: return 0;
    }
}

// A scalar as an integer; 0 for strings and arrays.
uint64_t read_int(Reader & r, uint32_t t) {
    switch (t) {
        case U8: return r.get<uint8_t>();
        case I8: return (uint64_t) r.get<int8_t>();
        case U16: return r.get<uint16_t>();
        case I16: return (uint64_t) r.get<int16_t>();
        case U32: return r.get<uint32_t>();
        case I32: return (uint64_t) r.get<int32_t>();
        case U64: return r.get<uint64_t>();
        case I64: return (uint64_t) r.get<int64_t>();
        case BOOL: return r.get<uint8_t>();
        case F32: return (uint64_t) r.get<float>();
        case F64: return (uint64_t) r.get<double>();
        default: return 0;
    }
}

std::string lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

}  // namespace

// The vision projector for a model: an "mmproj" .gguf in the same folder.
// With several, the one whose name shares the longest start with the
// model's, once "mmproj" and separators are set aside
// ("mmproj-gemma-4-E4B-f16.gguf" for "gemma-4-E4B_q4_0-it.gguf").
std::string find_mmproj(const std::string & model_path) {
    const size_t slash = model_path.find_last_of('/');
    const std::string dir = model_path.substr(0, slash);
    const auto key = [](std::string n) {
        n = lower(n);
        if (const size_t at = n.find("mmproj"); at != std::string::npos) {
            n.erase(at, 6);
        }
        n.erase(std::remove_if(n.begin(), n.end(), [](char c) { return c == '-' || c == '_' || c == '.'; }), n.end());
        return n;
    };
    const std::string want = key(model_path.substr(slash + 1));
    std::string best;
    size_t      best_len = 0;
    DIR * d = opendir(dir.c_str());
    if (!d) {
        return best;
    }
    while (dirent * e = readdir(d)) {
        const std::string n = e->d_name;
        if (lower(n).find("mmproj") == std::string::npos || n.size() < 6 || lower(n.substr(n.size() - 5)) != ".gguf") {
            continue;
        }
        const std::string k = key(n);
        size_t common = 0;
        while (common < k.size() && common < want.size() && k[common] == want[common]) {
            ++common;
        }
        // At least the family's name in common ("gemma4e4b"), so a lone
        // projector of another model is not paired.
        if (common >= 5 && common > best_len) {
            best = dir + "/" + n;
            best_len = common;
        }
    }
    closedir(d);
    return best;
}

namespace {

constexpr const char * kMuse = "muse-glimmer";

// The size of a tensor, from the offsets in the table behind the metadata: up to the next one's start. 0 if it is not
// there, is the last one, or the table is cut off (the start of a remote file).
uint64_t tensor_bytes(Reader r, uint64_t n_tensors, const std::string & name) {
    std::vector<uint64_t> starts;
    uint64_t own = UINT64_MAX;
    for (uint64_t i = 0; i < n_tensors && !r.bad; i++) {
        const std::string tensor = r.str();
        const uint32_t dims = r.get<uint32_t>();
        r.skip(dims <= 4 ? dims * 8 + 4 : 0);  // the dimensions and the type
        const uint64_t start = r.get<uint64_t>();
        r.bad = r.bad || dims > 4;
        starts.push_back(start);
        if (tensor == name) {
            own = start;
        }
    }
    uint64_t next = UINT64_MAX;
    for (const uint64_t start : starts) {
        if (start > own) {
            next = std::min(next, start);
        }
    }
    return r.bad || next == UINT64_MAX ? 0 : next - own;
}

// Reads a GGUF header from `f` (and closes it). `file_bytes` is the whole
// file's size when `f` holds only its start; 0 to measure `f`.
ModelInfo parse_model_info(Reader r, const std::string & path, uint64_t file_bytes) {
    FILE * f = r.f;
    ModelInfo m;
    m.path      = path;
    m.file_name = path.substr(path.find_last_of('/') + 1);
    m.name      = m.file_name;

    if (!f && !r.mem) {
        m.error = "Cannot open the file";
        return m;
    }
    if (r.get<uint32_t>() != 0x46554747u) {  // "GGUF"
        if (f) {
            std::fclose(f);
        }
        m.error = "Not a GGUF file";
        return m;
    }
    r.get<uint32_t>();  // version
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();

    std::map<std::string, uint64_t> ints;  // every scalar, and the largest element of numeric arrays
    std::map<std::string, std::string> strs;
    std::optional<uint32_t> file_type;
    bool file_type_seen = false;
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        const std::string key = r.str();
        const uint32_t    t   = r.get<uint32_t>();
        if (key == "general.file_type") {
            const bool duplicate = file_type_seen;
            file_type_seen = true;
            file_type.reset();
            if (t == U32) {
                const uint32_t value = r.get<uint32_t>();
                // llama's 1024 denotes guessed/unspecified, not measured metadata.
                if (!duplicate && value != 1024) file_type = value;
                continue;
            }
            if (const uint64_t bytes = scalar_size(t)) {
                r.skip(bytes); // Never cast malformed float/negative metadata to an integer.
                continue;
            }
            if (t != STRING) {
                r.bad = true; // Arrays/unknown types are invalid here; never numerically coerce them.
                continue;
            }
            // A noncanonical string can be consumed by the existing bounded
            // string reader, but never supplies quantization metadata.
        }
        if (t == STRING) {
            strs[key] = r.str();
        } else if (t == ARRAY) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n  = r.get<uint64_t>();
            if (et == STRING) {
                for (uint64_t j = 0; j < n && !r.bad; j++) {
                    r.skip(r.get<uint64_t>());
                }
            } else if (n <= 4096) {  // per-layer values, such as head_count_kv
                uint64_t mx = 0;
                for (uint64_t j = 0; j < n; j++) {
                    mx = std::max(mx, read_int(r, et));
                }
                ints[key] = mx;
            } else {
                r.skip(n * scalar_size(et));  // vocabularies and the like
            }
        } else {
            ints[key] = read_int(r, t);
        }
    }
    const bool muse = !r.bad && strs["general.architecture"] == kMuse;
    const uint64_t on_drive = muse ? tensor_bytes(r, n_tensors, "token_embd.weight") : 0;
    long measured_bytes = -1;
    if (f && std::fseek(f, 0, SEEK_END) == 0) {
        measured_bytes = std::ftell(f);
    }
    m.file_bytes = file_bytes ? file_bytes : f ? (measured_bytes >= 0 ? (uint64_t) measured_bytes : 0) : r.size;
    if (f) {
        std::fclose(f);
    }
    if (r.bad) {
        m.error = "Its metadata could not be read";
        return m;
    }

    if (f && !file_bytes && measured_bytes < 0) {
        m.error = "The file's size is not known";
        return m; // No optimistic zero-byte memory plan after a failed seek.
    }
    m.file_type = file_type;
    m.arch = strs["general.architecture"];
    if (!strs["general.name"].empty()) {
        m.name = strs["general.name"];
    }
    const std::string a = m.arch + ".";
    auto num = [&](const std::string & k, uint64_t def = 0) {
        auto it = ints.find(a + k);
        return it == ints.end() ? def : it->second;
    };
    // block_count includes the MTP blocks some files carry (Qwen 3.8's
    // UD-Q2_K_XL has 65); they are not part of the main stack.
    m.n_layer         = (uint32_t) (num("block_count") - num("nextn_predict_layers"));
    const uint64_t n_head = num("attention.head_count");
    m.n_head_kv       = (uint32_t) num("attention.head_count_kv", n_head);
    const uint64_t n_embd = num("embedding_length");
    const uint64_t head_dim = n_head ? n_embd / n_head : 0;
    m.n_embd          = (uint32_t) n_embd;
    m.key_length      = (uint32_t) num("attention.key_length", head_dim);
    m.value_length    = (uint32_t) num("attention.value_length", head_dim);
    m.full_attn_every = (uint32_t) std::max<uint64_t>(1, num("full_attention_interval", 1));
    m.n_ctx_train     = (uint32_t) num("context_length");
    m.n_expert        = (uint32_t) num("expert_count");
    m.n_draft         = (uint32_t) num("nextn_predict_layers");

    // Recurrent layers (Gated DeltaNet, Mamba): a fixed f32 state each,
    // the recurrent matrix plus the convolution window.
    const uint64_t inner = num("ssm.inner_size"), state = num("ssm.state_size");
    if (inner && state) {
        const uint64_t groups = num("ssm.group_count", 1), conv = num("ssm.conv_kernel", 4);
        const uint64_t n_rec  = m.n_layer - m.n_kv_layers();
        m.state_bytes = n_rec * (inner * state + (conv - 1) * (inner + 2 * groups * state)) * 4;
    }
    if (muse) {
        m.resident_bytes = m.file_bytes - std::min(on_drive, m.file_bytes);
    }
    m.ok = m.n_layer > 0;
    if (!m.ok) {
        m.error = "No layer count for architecture '" + m.arch + "'";
    }
    return m;
}

}  // namespace

ModelInfo read_model_info(const std::string & path) {
    Reader r;
    r.f = std::fopen(path.c_str(), "rb");
    std::vector<char> buffer(1u << 20);
    if (r.f) {
        std::setvbuf(r.f, buffer.data(), _IOFBF, buffer.size());
    }
    ModelInfo m = parse_model_info(r, path, 0);
    if (m.pack = is_pack(path); m.pack) {
        m.file_name = model_name(path);
        m.resident_bytes = m.file_bytes;
        vy_expert_header head = {};
        if (FILE * first = std::fopen((path.substr(0, path.find_last_of('/') + 1) + "part-000").c_str(), "rb"); first) {
            if (std::fread(&head, sizeof(head), 1, first) == 1 && std::memcmp(head.magic, "NXEXPRT1", 8) == 0) {
                m.embedding_bytes = (uint64_t) head.embedding_row * head.embedding_rows;
            }
            std::fclose(first);
        }
        char part[16];
        struct stat st = {};
        for (int i = 0; std::snprintf(part, sizeof(part), "part-%03d", i), stat((path.substr(0, path.find_last_of('/') + 1) + part).c_str(), &st) == 0; i++) m.file_bytes += (uint64_t) st.st_size;
        return m;
    }
    // The other files of a split model.
    int of = 0, end = 0;
    if (const size_t at = path.rfind("-00001-of-"); at != std::string::npos && std::sscanf(path.c_str() + at, "-00001-of-%5d.gguf%n", &of, &end) == 1 && path.size() == at + end) {
        for (int i = 2; i <= of; i++) {
            char part[32];
            struct stat st = {};
            std::snprintf(part, sizeof(part), "-%05d-of-%05d.gguf", i, of);
            if (stat((path.substr(0, at) + part).c_str(), &st) == 0) m.file_bytes += (uint64_t) st.st_size;
            else if (!m.whole()) m.ok = false, m.error = "Part " + std::to_string(i) + " of " + std::to_string(of) + " is not there";
        }
    }
    m.mmproj = find_mmproj(path);
    if (!m.mmproj.empty()) {
        struct stat st = {};
        m.mmproj_bytes = stat(m.mmproj.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
    }
    if (m.arch == kMuse) {
        m.drafter = find_drafter(path);
        struct stat st = {};
        m.drafter_bytes = !m.drafter.empty() && stat(m.drafter.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
    }
    return m;
}

ModelInfo read_model_header(const std::string & name, const std::string & head, uint64_t file_bytes) {
    Reader r;
    r.mem  = head.data();
    r.size = head.size();
    return parse_model_info(r, name, file_bytes);
}

double kv_bytes_per_token(const ModelInfo & m, const std::string & type) {
    const double per_elem = type == "f16" ? 2.0 : type == "q8_0" ? 34.0 / 32 : 18.0 / 32;  // q4_0
    return (double) m.n_kv_layers() * m.n_head_kv * (m.key_length + m.value_length) * per_elem;
}

// Sampling as each model's authors recommend it. Settings the planner works
// out (context, cache type) are not here.
const std::vector<Preset> & presets() {
    static const std::vector<Preset> table = {
        // Before qwen3.8, which it is built on: Prism's sampling from the model card.
        { "bonsai", "Ternary Bonsai 2", "Qwen 3.8 27B in ternary weights; Q2_0 from scripts/pq2-to-q2_0.py",
          { "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.05" } },
        { "qwen3.8", "Qwen 3.8", "27B hybrid Gated DeltaNet; UD-Q2_K_XL holds 64k context on the GPU",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "qwen3.6", "Qwen 3.6", "MoE 35B-A3B or dense 27B; the MoE decodes fastest",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "qwen3.5", "Qwen 3.5", "hybrid like 3.8; 9B at Q4_K_M leaves room for long context",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "ornith", "Ornith 1.5", "Qwen 3.5 based 9B",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "gemma", "Gemma 4", "12B at Q3_K_M / IQ4_XS, E4B at Q4_0",
          { "--temp", "1.0", "--top-p", "0.95", "--top-k", "64" } },
        { "gpt-oss", "gpt-oss", "20B MoE, 3.6B active; MXFP4 is its only size, so context stays short",
          { "--temp", "1.0", "--top-p", "1.0" }, 16384 },
        { "granite", "Granite 4.2", "3B and 8B, fast and plain",
          { "--temp", "0.0" } },
        { "nemotron", "Nemotron 3 Nano", "hybrid Mamba, 1M context trained",
          { "--temp", "0.6", "--top-p", "0.95" } },
        { "mistral", "Mistral", "7B v0.3 and the Small line",
          { "--temp", "0.15" } },
        { "llama", "Llama 3", "8B fits at any 4-bit quant",
          { "--temp", "0.6", "--top-p", "0.9" } },
    };
    return table;
}

const Preset * find_preset(const ModelInfo & m) {
    const std::string hay = lower(m.file_name + " " + m.name + " " + m.arch);
    for (const auto & p : presets()) {
        if (hay.find(p.match) != std::string::npos) {
            return &p;
        }
    }
    return nullptr;
}

Plan plan_model(const ModelInfo & m, double budget_gib, uint32_t ctx_cap, const char * kv_force) {
    Plan p;
    const Preset * preset = find_preset(m);
    if (preset && preset->max_ctx) {
        ctx_cap = std::min(ctx_cap, preset->max_ctx);
    }
    if (m.n_ctx_train) {
        ctx_cap = std::min(ctx_cap, m.n_ctx_train);
    }
    p.weights_gib = (m.file_bytes + m.mmproj_bytes) / kGiB;
    p.state_gib   = m.state_bytes / kGiB;
    // Compute buffers and the CPU side (the title heap shares the pool), plus
    // one prompt checkpoint of the recurrent state. Calibrated on the console:
    // Qwen3.8-27B UD-Q2_K_XL at 64k with a q4_0 cache ran with 11.38 GiB free.
    // ponytail: 0.25 GiB for the image encoder's buffers is a guess; measure on the console.
    p.reserve_gib = 0.75 + p.state_gib + (m.mmproj.empty() ? 0.0 : 0.25);

    // The longest context first, and at each length the best cache that fits.
    static const uint32_t ctxs[]  = { 131072, 65536, 32768, 16384, 8192, 4096 };
    static const char *   types[] = { "f16", "q8_0", "q4_0" };
    for (uint32_t ctx : ctxs) {
        if (ctx > ctx_cap) {
            continue;
        }
        for (const char * t : types) {
            if (kv_force && std::strcmp(t, kv_force) != 0) {
                continue;
            }
            // f16 only where it is cheap: q8_0 costs nothing measurable in quality.
            if (!kv_force && std::strcmp(t, "f16") == 0 && ctx > 8192) {
                continue;
            }
            const double kv    = kv_bytes_per_token(m, t) * ctx / kGiB;
            const double total = p.weights_gib + kv + p.state_gib + p.reserve_gib;
            if (total <= budget_gib) {
                p.fits = true;
                p.ctx = ctx;
                p.kv_type = t;
                p.kv_gib = kv;
                p.total_gib = total;
                break;
            }
        }
        if (p.fits) {
            break;
        }
    }

    char why[160];
    if (!p.fits) {
        p.total_gib = p.weights_gib + p.state_gib + p.reserve_gib;
        std::snprintf(why, sizeof(why), "Needs %.1f GiB with a 4k context; %.1f GiB is free", p.total_gib, budget_gib);
        p.why = why;
        return p;
    }
    std::snprintf(why, sizeof(why), "%uk context, %s cache%s: %.1f of %.1f GiB", p.ctx / 1024, p.kv_type.c_str(),
                  m.mmproj.empty() ? "" : ", images", p.total_gib, budget_gib);
    p.why = why;

    p.args = { "-m", m.path, "-ngl", "999", "-fit", "off", "-lm", "none",
               "-c", std::to_string(p.ctx), "-fa", "on", "-ctk", p.kv_type, "-ctv", p.kv_type,
               "-b", "256", "-ub", "64", "-np", "1",
               // One prompt checkpoint and no RAM cache: llama-server's defaults
               // (32 checkpoints, 8 GiB) are for a PC, and the CPU shares this pool.
               "-ctxcp", "1", "-cram", "0",
               "--host", "0.0.0.0", "--port", "8081" };
    if (!m.mmproj.empty()) {
        p.args.insert(p.args.end(), { "--mmproj", m.mmproj });
    }
    if (preset) {
        p.args.insert(p.args.end(), preset->args.begin(), preset->args.end());
    }
    return p;
}

bool is_pack(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    struct stat st = {};
    return slash != std::string::npos && path.compare(slash, std::string::npos, "/model.gguf") == 0 &&
           stat(path.c_str(), &st) == 0 && stat((path.substr(0, slash) + "/part-000").c_str(), &st) == 0;
}

std::string model_name(const std::string & path) {
    std::string p = path;
    if (is_pack(p)) {
        p.resize(p.find_last_of('/'));
        for (const std::string end : { "-experts", "-pack" })
            if (p.size() > end.size() && p.compare(p.size() - end.size(), end.size(), end) == 0) p.resize(p.size() - end.size());
        return p.substr(p.find_last_of('/') + 1);
    }
    p = p.substr(p.find_last_of('/') + 1);
    if (p.size() > 5 && lower(p.substr(p.size() - 5)) == ".gguf") p.resize(p.size() - 5);
    int of = 0, end = 0;  // the first part of a split model
    if (const size_t at = p.rfind("-00001-of-"); at != std::string::npos && at && std::sscanf(p.c_str() + at, "-00001-of-%5d%n", &of, &end) == 1 && p.size() == at + end) p.resize(at);
    return p;
}

namespace {
std::vector<std::string> names_in(const std::string & dir) {
    std::vector<std::string> out;
    if (DIR * d = opendir(dir.c_str())) {
        while (const dirent * e = readdir(d)) if (e->d_name[0] != '.') out.push_back(e->d_name);
        closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}
bool is_model_file(const std::string & n) {
    if (n.size() < 6 || lower(n.substr(n.size() - 5)) != ".gguf") return false;
    return n.find("-of-") == std::string::npos || n.find("-00001-of-") != std::string::npos;  // of a split model, the first part
}
}  // namespace

std::string find_table(const std::vector<std::string> & dirs, const std::string & pack) {
    struct stat st = {};
    if (const size_t slash = pack.find_last_of('/'); slash != std::string::npos && slash > 0) {
        const std::string folder = pack.substr(0, slash), own = folder.substr(0, folder.find_last_of('/') + 1) + model_name(pack) + "-ngram";
        if (stat((own + "/part-000").c_str(), &st) == 0) return own;
    }
    for (const auto & d : dirs)
        for (const auto & n : names_in(d)) {
            const std::string path = d + "/" + n;
            if (lower(n).find("ngram") == std::string::npos) continue;
            if (is_model_file(n) || stat((path + "/part-000").c_str(), &st) == 0) return path;
            for (const auto & inner : names_in(path)) if (is_model_file(inner)) return path + "/" + inner;
        }
    return {};
}

// What was measured on the console (docs/BENCHMARKS.md): the time for a token depends on the share of the experts that is not
// in memory, and hardly on the types of the weights. The mean of four kinds of text, so a real one may be 15 % off.
static double pack_speed(double in_memory, bool drafts) {
    const double missing = 1 - std::clamp(in_memory, 0.0, 1.0), ms = 9.6 + 16 * missing + 81 * std::pow(missing, 3.8);
    return 1000 / (drafts ? ms : ms * 1.34);
}

Plan plan_pack(const ModelInfo & m, double budget_gib, uint32_t ctx_cap, const char * kv_force, bool drafts, const std::string & table) {
    Plan p;
    const std::string k = kv_force ? kv_force : "q8_0", v = kv_force ? kv_force : "q4_0";
    // A Qwen4's cache starts at 32k and grows with the conversation, taking experts out of memory as it does. The engine
    // shortens a context that would leave too few of them.
    const uint32_t start = 32768;
    p.ctx = std::min({ ctx_cap, m.arch == "qwen4exp" ? 524288u : start, m.n_ctx_train ? m.n_ctx_train : start });
    p.kv_type = k == v ? k : k + " and " + v;
    p.kv_gib = (kv_bytes_per_token(m, k) + kv_bytes_per_token(m, v)) / 2 * std::min(p.ctx, start) / kGiB;
    p.state_gib = m.state_bytes / kGiB;
    p.reserve_gib = 1.0;  // buffers and the CPU side, as the engine keeps back on the console
    p.weights_gib = (m.resident_bytes - m.embedding_bytes) / kGiB;
    const double fixed = p.weights_gib + p.kv_gib + p.state_gib + p.reserve_gib, experts = (m.file_bytes - m.resident_bytes - m.embedding_bytes) / kGiB;
    const double room = budget_gib - fixed;
    char why[200];
    if (m.arch != "qwen4exp" && m.arch != "qwen35moe") p.why = "The engine does not know this kind of model yet (" + m.arch + ")";
    else if (m.arch == "qwen4exp" && table.empty()) p.why = "Needs its table of n-grams, which is not there";
    else if (room < 1.5) {
        std::snprintf(why, sizeof(why), "Leaves %.1f GiB for its experts; %.1f GiB is free", std::max(0.0, room), budget_gib);
        p.why = why;
    } else {
        p.fits = true;
        p.total_gib = fixed + std::min(room, experts);
        p.speed = pack_speed(room / experts, drafts && m.n_draft);
        std::snprintf(why, sizeof(why), "Up to %uk context, %s cache. %s", p.ctx / 1024, p.kv_type.c_str(),
                      room >= experts ? "All experts stay in memory." : "The experts it needs most stay in memory, the others are read from the drive.");
        p.why = why;
        p.args = { "-m", m.path, "--host", "0.0.0.0", "--port", "8081", "--ctx", std::to_string(p.ctx), "-ctk", k, "-ctv", v };
        if (drafts && m.n_draft) p.args.insert(p.args.end(), { "--mtp", "--mtp-draft", "4" });
    }
    return p;
}

std::string find_drafter(const std::string & model_path) {
    const std::string dir = model_path.substr(0, model_path.find_last_of('/'));
    for (const auto & n : names_in(dir)) {
        const std::string low = lower(n), path = dir + "/" + n;
        if (!is_model_file(n) || path == model_path || low.find("mmproj") != std::string::npos ||
            (low.find("dflash") == std::string::npos && low.find("draft") == std::string::npos && low.find("assistant") == std::string::npos)) continue;
        Reader r;
        r.f = std::fopen(path.c_str(), "rb");
        const ModelInfo m = parse_model_info(r, path, 0);
        // Qwen4 has drafters of the same kind: this one has to be as wide as Muse.
        if (m.arch == "dflash" && m.n_embd == 6656) return path;
    }
    return {};
}

bool runs_on_veyra(const ModelInfo & m, bool muse) { return m.pack || (muse && m.arch == kMuse); }

uint32_t kept_texts_mib(uint32_t wish_gib, double free_gib, double kept_gib) {
    const double gib = free_gib > 0 ? std::min<double>(wish_gib, (free_gib + kept_gib) / 4) : wish_gib;
    return gib < 3 ? 0 : (uint32_t) (gib * 1024);
}

Plan plan_muse(const ModelInfo & m, double budget_gib, uint32_t ctx_cap, const char * kv_force, bool drafts) {
    // docs/ENGINE.md has the sums. The engine reads prompts of up to 32k in pieces of 512 tokens and longer ones in pieces
    // of 128, so a short context has larger buffers.
    constexpr uint32_t kPiece = 32768;
    const auto reserve = [](uint32_t ctx) { return ctx > kPiece ? 0.70 : 0.85; };
    const auto row = [&](const std::string & type) { return 13.0 * 256 * (type == "f16" ? 2.0 : type == "q8_0" ? 34.0 / 32 : 18.0 / 32); };
    Plan p;
    std::string k = kv_force ? kv_force : "q8_0";
    const std::string v = kv_force ? kv_force : "q4_0";
    const uint32_t cap = std::min({ ctx_cap, 524288u, m.n_ctx_train ? m.n_ctx_train : kPiece });
    p.weights_gib = m.resident_bytes / kGiB;
    // The projector's weights stay on the drive; 0.25 GiB for an image's buffers is a guess, as in plan_model.
    const double base = budget_gib - p.weights_gib - (m.mmproj.empty() ? 0.0 : 0.25);
    const auto longest = [&](double bytes_per_token) -> uint32_t {
        for (uint32_t ctx = cap / kPiece * kPiece; ctx; ctx -= kPiece)
            if (ctx * bytes_per_token / kGiB + reserve(ctx) <= base) return ctx;
        for (uint32_t ctx : { 16384u, 8192u, 4096u })
            if (ctx <= cap && ctx * bytes_per_token / kGiB + reserve(ctx) <= base) return ctx;
        return 0;
    };
    // 4-bit keys cost this model nothing that could be measured (docs/BENCHMARKS.md), so they are taken where they give
    // more context.
    if (!kv_force && longest(2 * row("q4_0")) > longest(row(k) + row(v))) k = "q4_0";
    p.kv_type = k == v ? k : k + " and " + v;
    const double token = row(k) + row(v);
    p.ctx = longest(token);
    p.reserve_gib = reserve(p.ctx) + (m.mmproj.empty() ? 0.0 : 0.25);
    char why[240];
    if (!p.ctx) {
        p.total_gib = p.weights_gib + p.reserve_gib;
        std::snprintf(why, sizeof(why), "Needs %.1f GiB with a 4k context; %.1f GiB is free", p.total_gib + 4096 * token / kGiB, budget_gib);
        p.why = why;
        return p;
    }
    p.fits = true;
    const double drafter = m.drafter_bytes / kGiB + 0.15, room = base - reserve(p.ctx);
    const double start = std::min(p.ctx, kPiece) * token / kGiB;  // what the cache takes before the first word
    const bool wanted = drafts && !m.drafter.empty();
    drafts = wanted && start + drafter <= room;
    p.kv_gib = start;
    p.total_gib = p.weights_gib + p.reserve_gib + start + (drafts ? drafter : 0.0);
    int n = std::snprintf(why, sizeof(why), "Up to %uk context, %s cache.", p.ctx / 1024, p.kv_type.c_str());
    if (const double until = (room - drafter) * kGiB / token; drafts && until < p.ctx)
        n += std::snprintf(why + n, sizeof(why) - n, " Drafts up to about %.0fk.", std::floor(until / 10240) * 10);
    if (wanted && !drafts) n += std::snprintf(why + n, sizeof(why) - n, " No room for drafts.");
    p.why = why;
    p.args = { "-m", m.path, "--host", "0.0.0.0", "--port", "8081", "--ctx", std::to_string(p.ctx), "-ctk", k, "-ctv", v };
    if (drafts) p.args.insert(p.args.end(), { "--mtp", m.drafter, "--mtp-draft", "4" });
    if (!m.mmproj.empty()) p.args.insert(p.args.end(), { "--vision", m.mmproj });
    return p;
}

std::vector<std::string> find_models(const std::vector<std::string> & dirs) {
    std::vector<std::string> out;
    for (const auto & d : dirs)
        for (const auto & n : names_in(d)) {
            const std::string low = lower(n);
            if (is_pack(d + "/" + n + "/model.gguf")) out.push_back(d + "/" + n + "/model.gguf");
            // Vision projectors and n-gram tables are not models on their own.
            else if (is_model_file(n) && low.find("mmproj") == std::string::npos && low.find("ngram") == std::string::npos) out.push_back(d + "/" + n);
        }
    std::sort(out.begin(), out.end(), [](const std::string & a, const std::string & b) {
        const std::string x = model_name(a), y = model_name(b);
        return x != y ? x < y : a < b;
    });
    return out;
}

}  // namespace veyra
