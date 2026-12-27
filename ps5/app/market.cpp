// SPDX-License-Identifier: GPL-3.0-or-later
#include "market.hpp"

#include "fetch.hpp"
#include "json_pick.hpp"
#include "model_plan.hpp"

#include <nlohmann/json.hpp>

extern "C" {
#include "vy_pack.h"
}

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace veyra {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr double       kGiB = 1073741824.0;
constexpr const char * kHub = "https://huggingface.co";
constexpr uint64_t     kLongestHeader = 64u << 20;

// What to take if in doubt: the files the documentation measured, of the models that run on Veyra's own engine.
constexpr struct { const char * repo, * file, * arch; } kSuggested[] = {
    { "unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "qwen4exp" },
    { "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", "muse-glimmer" },
};

// The n-grams of Qwen4 35B A3B in 8 bits. Every variant that was looked at has these, some in fewer bits, so one table
// serves them all.
constexpr const char * kTableRepo = "unsloth/Qwen4-35B-A3B-GGUF";
constexpr const char * kTableFile = "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file";
constexpr const char * kTableHash = "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec";
constexpr uint64_t     kTableBytes = 21760487616;
constexpr const char * kTableFolder = "Qwen4-35B-A3B-ngram-Q8_0";

std::string url_encode(const std::string & s, bool path = false) {
    std::string out;
    char hex[4];
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || (path && c == '/')) {
            out += (char) c;
        } else {
            std::snprintf(hex, sizeof(hex), "%%%02X", c);
            out += hex;
        }
    }
    return out;
}

std::string address(const std::string & repo, const std::string & file) {
    return std::string(kHub) + "/" + repo + "/resolve/main/" + url_encode(file, true);
}

std::string small(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

std::string base_name(const std::string & file) { return file.substr(file.find_last_of('/') + 1); }

bool ends_with(const std::string & s, const std::string & end) {
    return s.size() > end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

// "NAME-00002-of-00003" as NAME, 2 and 3; false if it is not one of several.
bool split_name(const std::string & s, std::string * name, int * number, int * of) {
    int          end = 0;
    const size_t at = s.size() > 15 ? s.size() - 15 : 0;
    if (at == 0 || std::sscanf(s.c_str() + at, "-%5d-of-%5d%n", number, of, &end) != 2 || end != 15) {
        return false;
    }
    *name = s.substr(0, at);
    return true;
}

// The file's name without its folder, its ending and its number.
std::string stem(const std::string & file) {
    std::string s = base_name(file), name;
    int number, of;
    for (const char * end : { ".gguf", ".gguf_file" }) {
        if (ends_with(s, end)) {
            s.resize(s.size() - std::strlen(end));
        }
    }
    return split_name(s, &name, &number, &of) ? name : s;
}

// Whether a file's name says how its weights are kept, as "IQ3_XXS", "Q4_K_M" or "BF16" do. A model's does; patches and
// other companions have none.
bool says_type(const std::string & file) {
    const std::string s = "-" + small(stem(file));
    for (size_t i = 1; i + 1 < s.size(); i++) {
        const bool start = !std::isalnum((unsigned char) s[i - 1]) || s[i - 1] == 'i' || s[i - 1] == 't' || s[i - 1] == 'b';
        if (start && ((s[i] == 'q' && std::isdigit((unsigned char) s[i + 1])) || s.compare(i, 3, "f16") == 0 || s.compare(i, 3, "f32") == 0 || s.compare(i, 3, "fp4") == 0)) {
            return true;
        }
    }
    return false;
}

// Variants are often called like the original, and only their repository says what was done to them. So the words that are
// only in its name are added: "Qwen4-35B-A3B-UD-IQ3_XXS-Huihui-abliterated".
std::string telling_name(const std::string & repo, const std::string & file) {
    std::string name = stem(file), word;
    for (const char c : base_name(repo) + "-") {
        if (c != '-' && c != '_' && c != '.') {
            word += c;
            continue;
        }
        const std::string w = small(word);
        if (!w.empty() && w != "gguf" && w != "i1" && small(name).find(w) == std::string::npos) {
            name += "-" + word;
        }
        word.clear();
    }
    return name;
}

constexpr const char * kOrigin = "origin.txt";  // in a Qwen4's folder: the repository and file, and its hash

// A whole answer as JSON, or nothing with `error` set.
nlohmann::json ask(const std::string & url, std::string * error) {
    std::string body;
    const FetchResult r = https_get(url, [&](const char * p, size_t n) {
        body.append(p, n);
        return body.size() < (64u << 20);
    });
    if (!r.error.empty()) {
        // It answers 401 for a repository that does not exist, in words about a password.
        const bool repository = url.find("/api/models/") != std::string::npos;
        *error = repository && (r.status == 401 || r.status == 403 || r.status == 404) ? "Hugging Face has no public repository of that name" : r.error;
        return nullptr;
    }
    nlohmann::json j = nlohmann::json::parse(body, nullptr, false);
    if (j.is_discarded()) {
        *error = "Hugging Face's answer makes no sense";
    }
    return j;
}

// What Hugging Face knows about a repository's models. It read one of the files, and says nothing about the architecture if
// that was a table of n-grams; then the name has to do, until the headers are read.
void learn(MarketRepo & r, const nlohmann::json & j) {
    if (j.is_object() && j.contains("gguf") && j["gguf"].is_object()) {
        r.arch = pick(j["gguf"], "architecture", std::string());
        r.weights = pick(j["gguf"], "total", (uint64_t) 0);
    }
    if (r.arch.empty() && small(r.id).find("qwen4-35b-a3b") != std::string::npos) {
        r.arch = "qwen4exp";
    }
}

// On a thread with enough stack for a connection; the console's own choice is small.
bool on_thread(std::function<void()> job) {
    pthread_t      t;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 1u << 20);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    auto work = std::make_unique<std::function<void()>>(std::move(job));
    const bool ok = pthread_create(&t, &attr, [](void * w) -> void * {
        const std::unique_ptr<std::function<void()>> own((std::function<void()> *) w);
        (*own)();
        return nullptr;
    }, work.get()) == 0;
    pthread_attr_destroy(&attr);
    if (ok) {
        (void) work.release();
    }
    return ok;
}

// Collects the start of a GGUF until its header is whole.
struct Head {
    uint64_t      file_bytes;
    std::string   bytes;
    vy_pack_about about = {};
    int           look = 0;    // as vy_pack_look(): 0 as long as more is needed
    size_t        next = 1u << 20;
    char          why[VY_PACK_WHY] = "";

    explicit Head(uint64_t size) : file_bytes(size) {}
    bool take(const char * p, size_t n) {  // false when that is enough
        bytes.append(p, n);
        if (bytes.size() >= next || bytes.size() >= file_bytes) {
            next = bytes.size() + bytes.size() / 4;
            look = vy_pack_look(bytes.data(), bytes.size(), file_bytes, &about, why);
        }
        return look == 0 && bytes.size() < kLongestHeader;
    }
    void end() {
        if (look == 0) {
            look = vy_pack_look(bytes.data(), bytes.size(), file_bytes, &about, why);
        }
    }
    Kind kind() const {
        return look == 0 ? Kind::unknown : about.kind == VY_PACK_EXPERTS ? Kind::model : about.kind == VY_PACK_PIECES ? Kind::table : Kind::file;
    }
};

// Finds the long lists of a GGUF's header, which are its vocabulary: where the first one starts, and where the last one
// ends, or 0 if the bytes break off before that.
void long_lists(const std::string & h, size_t * from, size_t * to) {
    static constexpr uint8_t kSize[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };  // by type; 8 is a text, 9 a list
    size_t at = 16, end = 0;
    *from = *to = 0;
    const auto number = [&](auto * value) {
        const bool ok = at + sizeof(*value) <= h.size();
        if (ok) {
            std::memcpy(value, &h[at], sizeof(*value)), at += sizeof(*value);
        }
        return ok;
    };
    const auto skip = [&](uint64_t bytes) { return bytes <= h.size() - at && (at += (size_t) bytes, true); };
    uint64_t values = 0, length = 0;
    if (!number(&values)) {
        return;
    }
    while (values--) {
        uint32_t type = 0;
        uint64_t count = 1;
        if (!number(&length) || !skip(length) || !number(&type)) {
            return;
        }
        const size_t start = at;
        const bool list = type == 9;
        if ((list && (!number(&type) || !number(&count))) || type > 12 || type == 9) {
            return;
        }
        const bool is_long = list && count >= 1000;
        *from = is_long && !*from ? start : *from;
        if (type != 8 && (count > h.size() || !skip(count * kSize[type]))) {
            return;
        }
        for (; type == 8 && count; count--) {
            if (!number(&length) || !skip(length)) {
                return;
            }
        }
        end = is_long ? at : end;
    }
    *to = end;
}

const char * const kStates[] = { "queued", "running", "retrying", "paused", "failed", "done" };
const char * const kKinds[] = { "unknown", "file", "model", "table" };

vy_pack_kind pack_kind(Kind k) { return k == Kind::model ? VY_PACK_EXPERTS : k == Kind::table ? VY_PACK_PIECES : VY_PACK_FILE; }

bool same(const MarketJob & a, const MarketJob & b) { return a.repo == b.repo && a.file == b.file && a.dir == b.dir; }

// The bytes [from, until) of a file on the drive, like https_stream().
bool file_stream(const std::string & path, uint64_t from, uint64_t until, const FetchSink & take, const std::function<bool(StreamStatus &)> & tick,
                 std::string * error) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        *error = "cannot open " + path;
        return false;
    }
    std::vector<char> some(8u << 20);
    StreamStatus s;
    auto last = Clock::now() - std::chrono::seconds(1);
    bool ok = true;
    for (uint64_t at = from; ok && at < until;) {
        if (since(last) >= 0.25) {
            last = Clock::now();
            ok = tick(s);
            continue;
        }
        const ssize_t n = pread(fd, some.data(), (size_t) std::min<uint64_t>(some.size(), until - at), (off_t) at);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            *error = "cannot read " + path + (n < 0 ? std::string(": ") + std::strerror(errno) : std::string());
            ok = false;
        } else if ((ok = take(some.data(), (size_t) n))) {
            at += (uint64_t) n, s.received += (uint64_t) n;
        }
    }
    close(fd);
    return ok;
}

}  // namespace

uint64_t MarketFile::all_bytes() const {
    uint64_t all = bytes;
    for (const auto & p : parts) {
        all += kind == Kind::model ? 0 : p.bytes;  // the other half of a Qwen4 is a table of n-grams in fewer bits
    }
    return all;
}

std::string MarketFile::title() const { return stem(name); }

std::string Download::name() const {
    std::string s = base_name(file), name;
    int number, of;
    if (kind == Kind::table) {
        return "Qwen4 35B A3B, table of n-grams";
    }
    if (kind == Kind::file && ends_with(s, ".gguf") && split_name(s.substr(0, s.size() - 5), &name, &number, &of)) {
        return (as.empty() ? name : as) + ", part " + std::to_string(number) + " of " + std::to_string(of);
    }
    return as.empty() ? stem(file) : as;
}

std::string Download::path() const {
    if (kind == Kind::table) {
        return dir + "/" + (file == kTableFile ? kTableFolder : stem(file) + "-ngram");
    }
    if (kind == Kind::model) {
        return dir + "/" + name();
    }
    const std::string s = base_name(file);
    return dir + "/" + (as.empty() ? s : as + s.substr(stem(file).size()));  // with its number and its ending
}

void Market::start(MarketPlace place) { place_ = std::move(place); }

MarketView Market::snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    MarketView v = view_;
    v.busy = browsing_;
    return v;
}

void Market::run(std::atomic<bool> & flag, std::function<void()> job) {
    if (flag.exchange(true)) {
        return;  // one at a time; the screen shows it is busy
    }
    if (!on_thread([&flag, job = std::move(job)] { job(); flag = false; })) {
        flag = false;
    }
}

// ------------------------------------------------------------- looking around

std::vector<MarketRepo> Market::find(const std::string & query, std::string * error) {
    const nlohmann::json j = ask(std::string(kHub) + "/api/models?filter=gguf&sort=downloads&direction=-1&limit=30&expand%5B%5D=gguf&expand%5B%5D=downloads" +
                                     (query.empty() ? "" : "&search=" + url_encode(query)), error);
    std::vector<MarketRepo> repos;
    const auto by_veyra = [&](const MarketRepo & r) { return r.qwen4() || (r.arch == "muse-glimmer" && place_.muse_on_veyra); };
    if (query.empty() && error->empty()) {
        for (const auto & s : kSuggested) {
            MarketRepo r;
            r.id = s.repo, r.arch = s.arch, r.veyra = by_veyra(r);
            repos.push_back(r);
        }
    }
    for (const auto & m : j.is_array() ? j : nlohmann::json::array()) {
        MarketRepo r;
        r.id = pick(m, "id", std::string());
        r.downloads = pick(m, "downloads", (uint64_t) 0);
        learn(r, m);
        r.veyra = by_veyra(r);
        const auto known = std::find_if(repos.begin(), repos.end(), [&](const MarketRepo & x) { return x.id == r.id; });
        if (known != repos.end()) {
            known->downloads = r.downloads;
        } else if (!r.id.empty()) {
            repos.push_back(r);
        }
    }
    return repos;
}

std::vector<MarketFile> Market::files_of(const std::string & repo, std::string * error, bool * qwen4) {
    MarketRepo about;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto & r : view_.repos) {
            about = r.id == repo ? r : about;
        }
    }
    if (about.arch.empty()) {
        std::string no_matter;
        const nlohmann::json j = ask(std::string(kHub) + "/api/models/" + repo + "?expand%5B%5D=gguf", &no_matter);
        about.id = repo;
        learn(about, j);
    }
    const nlohmann::json j = ask(std::string(kHub) + "/api/models/" + repo + "/tree/main?recursive=true", error);
    std::vector<MarketFile> files;
    std::vector<std::pair<std::string, MarketPart>> later;  // the second and later parts, by the path without its number
    for (const auto & e : j.is_array() ? j : nlohmann::json::array()) {
        const std::string path = pick(e, "path", std::string()), base = small(base_name(path));
        // Projectors, tables of n-grams, draft layers and statistics are not models of their own.
        if (!ends_with(path, ".gguf") || base.find("mmproj") != std::string::npos || base.find("ngram") != std::string::npos ||
            base.find("imatrix") != std::string::npos || base.rfind("ple-", 0) == 0 || base.rfind("mtp-", 0) == 0 || base.rfind("dflash", 0) == 0) {
            continue;
        }
        MarketFile f;
        f.name = path;
        f.bytes = pick(e, "size", (uint64_t) 0);
        if (e.contains("lfs") && e["lfs"].is_object()) {
            f.sha256 = pick(e["lfs"], "oid", std::string());
            f.bytes = pick(e["lfs"], "size", f.bytes);
        }
        std::string name;
        int number, of;
        if (split_name(path.substr(0, path.size() - 5), &name, &number, &of) && number != 1) {
            later.push_back({ name, f });
            continue;
        }
        for (const auto & s : kSuggested) {
            f.best = f.best || (repo == s.repo && path == s.file);
        }
        files.push_back(f);
    }
    // An adapter is no model either, whatever its name ends in.
    uint64_t most = 0;
    for (const auto & f : files) {
        most = std::max(most, f.bytes);
    }
    std::erase_if(files, [&](const MarketFile & f) { return f.bytes < most / 8 && small(base_name(f.name)).find("lora") != std::string::npos; });
    for (auto & f : files) {
        std::string name;
        int number, of;
        if (split_name(f.name.substr(0, f.name.size() - 5), &name, &number, &of)) {
            for (const auto & [first, part] : later) {
                if (first == name) {
                    f.parts.push_back(part);
                }
            }
        }
        if (about.qwen4()) {
            continue;  // its experts come from the drive, so its size does not decide
        }
        // Before the header is read: it fits if the weights and the planner's smallest reserve do. Of a Muse on Veyra's
        // engine, up to 2.5 GiB of embeddings stay on the drive.
        const bool muse = place_.muse_on_veyra && (about.arch == "muse-glimmer" || f.name.find("Muse-Glimmer") != std::string::npos);
        if (f.all_bytes() / kGiB + (muse ? -1.5 : 1.0) > place_.budget_gib) {
            f.fits = 0;
            f.plan = "too big: the weights alone need more than is free";
        }
    }
    // What to take first: of a Qwen4 the fastest, which is the smallest; of the others the best that fits, the largest.
    std::stable_sort(files.begin(), files.end(), [&](const MarketFile & a, const MarketFile & b) {
        const bool big = a.fits == 0, model = says_type(a.name);
        return a.best != b.best ? a.best : model != says_type(b.name) ? model : big != (b.fits == 0) ? !big : big ? a.all_bytes() < b.all_bytes() : about.qwen4() ? a.bytes < b.bytes : a.all_bytes() > b.all_bytes();
    });
    if (qwen4) {
        *qwen4 = about.qwen4();
    }
    return files;
}

bool Market::known(const std::string & repo, MarketFile & f) const {
    const auto found = judged_.find(repo + "/" + f.name + "@" + f.sha256);
    if (found == judged_.end()) {
        return false;
    }
    f = found->second;
    return true;
}

std::vector<MarketFile> Market::files_with_speed(const std::string & repo, std::string * error) {
    bool qwen4 = false;
    std::vector<MarketFile> files = files_of(repo, error, &qwen4);
    if (!qwen4) {
        return files;
    }
    const auto wanted = std::make_shared<int>();
    std::unique_lock<std::mutex> lock(mutex_);
    for (size_t i = files.size(); i-- > 0;) {
        if (!known(repo, files[i])) {
            plans_.push_back({ repo, files[i], wanted });
        }
    }
    more_planners(words_ ? 4 : 1);
    // Every job holds a share until it is done or dropped. What takes longer than an answer may is left without a speed.
    for (int tenths = 0; wanted.use_count() > 1 && tenths < 450; tenths++) {
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        lock.lock();
    }
    for (auto & f : files) {
        known(repo, f);
    }
    return files;
}

void Market::search(const std::string & query) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        view_.query = query;
        view_.status = "Searching";
        plans_.clear();
    }
    run(browsing_, [this, query] {
        std::string error;
        const std::vector<MarketRepo> repos = find(query, &error);
        std::lock_guard<std::mutex> lock(mutex_);
        if (view_.query != query) {
            return;  // a newer search replaced this one
        }
        view_.repos = repos;
        view_.open = -1;
        view_.table_bytes = need_table() ? kTableBytes : 0;
        view_.status = !error.empty() ? error : repos.empty() ? "Nothing found" : "";
    });
}

void Market::open_repo(int index) {
    std::string id;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (index < 0 || index >= (int) view_.repos.size()) {
            return;
        }
        id = view_.repos[(size_t) index].id;
        view_.open = index;
        view_.status = "Listing files";
        plans_.clear();
    }
    run(browsing_, [this, index, id] {
        std::string error;
        const std::vector<MarketFile> files = files_of(id, &error);
        std::lock_guard<std::mutex> lock(mutex_);
        if (view_.open == index && index < (int) view_.repos.size() && view_.repos[(size_t) index].id == id) {
            MarketRepo & r = view_.repos[(size_t) index];
            r.files = files;
            // Of a Qwen4 every file may run, and how fast is the question: all of them are read, the first one first.
            for (size_t i = files.size(); i-- > 0;) {
                MarketFile & f = r.files[i];
                if (!known(id, f) && r.qwen4()) {
                    f.checking = true;
                    plans_.push_back({ id, f });
                }
            }
            more_planners(words_ ? 4 : 1);  // the first one brings the vocabulary for the others
        }
        view_.status = !error.empty() ? error : files.empty() ? "No GGUF files in this repository" : "";
    });
}

// ------------------------------------------------------------- does it fit

// Checks wait in a queue, so one asked for while another (or a search) runs is not lost. They are kept by repository and
// file name: the lists can change while one waits.
void Market::plan_file(int repo, int file) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (repo < 0 || repo >= (int) view_.repos.size() || file < 0 || file >= (int) view_.repos[(size_t) repo].files.size()) {
        return;
    }
    MarketFile & f = view_.repos[(size_t) repo].files[(size_t) file];
    const std::string & id = view_.repos[(size_t) repo].id;
    const auto waits = std::find_if(plans_.begin(), plans_.end(), [&](const PlanJob & p) { return p.repo == id && p.file.name == f.name; });
    if (waits != plans_.end()) {
        std::rotate(waits, waits + 1, plans_.end());  // next
    } else if ((f.fits == -1 || f.fits == -2) && !f.checking) {
        f.checking = true;
        plan({ id, f });
    }
}

void Market::plan(PlanJob job) {
    plans_.push_back(std::move(job));
    more_planners(planners_ + 1);
}

void Market::more_planners(int most) {
    most = std::min({ most, loaded_ ? 2 : 4, planners_ + (int) plans_.size() });
    while (planners_ < most && on_thread([this] { planner(); })) {
        ++planners_;
    }
}

void Market::planner() {
    Https https;
    for (;;) {
        PlanJob job;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (plans_.empty()) {
                --planners_;
                return;
            }
            job = std::move(plans_.back());  // the newest first: what the cursor is on
            plans_.pop_back();
        }
        std::string error;
        const std::string header = read_header(https, job, &error);
        if (!error.empty()) {
            job.file.fits = -2, job.file.plan = error;
        } else {
            judge(job.file, header);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (error.empty()) {
            job.file.checking = false;
            judged_[job.repo + "/" + job.file.name + "@" + job.file.sha256] = job.file;
        }
        more_planners(4);
        for (auto & repo : view_.repos) {
            for (auto & f : repo.files) {
                if (repo.id == job.repo && f.name == job.file.name) {
                    f = job.file;
                    f.checking = false;
                }
            }
        }
    }
}

// The start of a file, until its header is whole. Of a Qwen4's 11 MB all but 0.1 are the vocabulary, which is the same
// in every variant, so only the first one is asked for it.
std::string Market::read_header(Https & https, const PlanJob & job, std::string * error) {
    const std::string url = address(job.repo, job.file.name);
    const uint64_t most = std::min(job.file.bytes, kLongestHeader);
    const auto more = [&](Head & head, uint64_t bytes) {
        const FetchResult r = https.get(url, [&](const char * p, size_t n) { return head.take(p, n); }, head.bytes.size(),
                                        std::min<uint64_t>(bytes, most - head.bytes.size()));
        head.end();
        *error = head.look == 0 ? r.error : "";
        return head.look == 0 && r.error.empty() && head.bytes.size() < most;  // whether there is more to ask for
    };
    std::shared_ptr<const std::string> words;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        words = words_;
    }
    size_t from = 0, to = 0;
    std::string why;
    Head head(job.file.bytes);
    if (words && more(head, 64u << 10)) {
        long_lists(head.bytes, &from, &to);
        const size_t have = head.bytes.size() - from;
        if (from && !to && have < words->size() && !words->compare(0, have, head.bytes, from, have)) {
            Head guess = head;
            guess.bytes.append(*words, have);
            for (uint64_t piece = 128u << 10; more(guess, piece); piece *= 4) {}
            if (guess.look == 1 && guess.kind() == Kind::model) {
                return std::move(guess.bytes);
            }
        }
    }
    if (head.bytes.empty() || (head.look == 0 && error->empty() && head.bytes.size() < most)) {
        https_stream(url, head.bytes.size(), most, [&](const char * p, size_t n) { return head.take(p, n); }, [&](StreamStatus & s) {
            s.connections = loaded_ ? 4 : 8;
            *error = s.error;
            return s.failures < 2 * s.connections;
        }, &why, 1u << 20);
        head.end();
        *error = head.look != 0 ? "" : why.empty() ? *error : why;
    }
    if (head.look == 1 && head.kind() == Kind::model) {
        long_lists(head.bytes, &from, &to);
        if (to > from + (1u << 20)) {
            const auto found = std::make_shared<const std::string>(head.bytes, from, to - from);
            std::lock_guard<std::mutex> lock(mutex_);
            words_ = found;
        }
    }
    return std::move(head.bytes);
}

void Market::judge(MarketFile & f, const std::string & start) const {
    Head head(f.bytes);
    head.look = vy_pack_look(start.data(), start.size(), f.bytes, &head.about, head.why);
    f.kind = head.kind();
    f.fits = -2;
    if (f.kind == Kind::model && head.look == 1) {
        ModelInfo m = read_model_header(f.name, start, head.about.rest + head.about.experts);
        m.pack = true, m.resident_bytes = head.about.rest, m.embedding_bytes = head.about.embeddings;
        const Plan p = plan_pack(m, place_.budget_gib, 524288, nullptr, true, "a table");
        f.fits = p.fits;
        f.speed = p.speed;
        f.plan = p.why;
    } else if (f.kind == Kind::file) {
        const ModelInfo m = read_model_header(f.name, start, f.all_bytes());
        const Plan p = runs_on_veyra(m, place_.muse_on_veyra) ? plan_muse(m, place_.budget_gib, 524288, nullptr, true) : plan_model(m, place_.budget_gib);
        f.fits = m.ok ? p.fits : -2;
        f.plan = m.ok ? p.why : m.arch.empty() ? "not a model of its own" : m.error;
    } else {
        f.plan = f.kind == Kind::table ? "a table of n-grams, not a model" : head.why[0] ? head.why : "its header is too long";
    }
}

bool Market::job(int repo, int file, const std::string & dir, MarketJob * out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (repo < 0 || repo >= (int) view_.repos.size() || file < 0 || file >= (int) view_.repos[(size_t) repo].files.size()) {
        return false;
    }
    const MarketFile & f = view_.repos[(size_t) repo].files[(size_t) file];
    *out = { view_.repos[(size_t) repo].id, f.name, f.sha256, dir, f.bytes, f.kind, f.parts };
    return true;
}

// ------------------------------------------------------------- the queue

void Market::save_queue() {
    nlohmann::json j = nlohmann::json::array();
    for (const auto & d : view_.downloads) {
        nlohmann::json parts = nlohmann::json::array();
        for (const auto & p : d.parts) {
            parts.push_back({ { "file", p.name }, { "sha256", p.sha256 }, { "bytes", p.bytes } });
        }
        j.push_back({ { "repo", d.repo }, { "file", d.file }, { "sha256", d.sha256 }, { "dir", d.dir }, { "bytes", d.bytes }, { "kind", kKinds[(int) d.kind] },
                      { "parts", parts }, { "as", d.as }, { "state", kStates[(int) d.state] }, { "note", d.note }, { "resume", d.resume } });
    }
    std::ofstream(place_.queue_file) << j.dump(1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
}

void Market::load_queue() {
    std::ifstream in(place_.queue_file);
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_array()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto & e : j) {
        Download d;
        d.repo = pick(e, "repo", std::string());
        d.file = pick(e, "file", std::string());
        d.sha256 = pick(e, "sha256", std::string());
        d.dir = pick(e, "dir", std::string());
        d.bytes = pick(e, "bytes", (uint64_t) 0);
        d.note = pick(e, "note", std::string());
        d.as = pick(e, "as", std::string());
        const std::string kind = pick(e, "kind", std::string()), state = pick(e, "state", std::string());
        for (int k = 0; k < 4; k++) {
            d.kind = kind == kKinds[k] ? (Kind) k : d.kind;
        }
        for (const auto & p : pick_list(e, "parts")) {
            d.parts.push_back({ pick(p, "file", std::string()), pick(p, "sha256", std::string()), pick(p, "bytes", (uint64_t) 0) });
        }
        // Running when the app stopped: carry on.
        d.state = state == "paused" ? DownloadState::paused : state == "failed" ? DownloadState::failed
                : state == "done" ? DownloadState::done : DownloadState::queued;
        // Veyra 1.1 wrote its partial files in another order, and its queues do not say the kind: those start anew.
        d.resume = kind.empty() ? 0 : pick(e, "resume", (uint64_t) 0);
        d.done = d.state == DownloadState::done ? d.bytes : d.resume;
        if (!d.file.empty()) {
            view_.downloads.push_back(d);
        }
    }
    work();
}

void Market::work() {
    if (!working_ && std::any_of(view_.downloads.begin(), view_.downloads.end(), [](const Download & d) { return d.state == DownloadState::queued; })) {
        working_ = on_thread([this] { worker(); });
    }
}

void Market::add(const MarketJob & job) {
    Download d;
    static_cast<MarketJob &>(d) = job;
    std::erase_if(view_.downloads, [&](const Download & x) { return x.state == DownloadState::done && same(x, job); });
    view_.downloads.push_back(d);
}

bool Market::need_table() const {
    return find_table(place_.model_dirs).empty() && std::none_of(view_.downloads.begin(), view_.downloads.end(), [](const Download & d) {
        return d.kind == Kind::table && d.state != DownloadState::done;
    });
}

bool Market::choose_name(MarketJob & job) const {
    if (job.repo.empty() || job.kind == Kind::table || !job.as.empty()) {
        return true;
    }
    // 0: nothing has this name, 1: another model has it, 2: this one is there.
    const auto taken = [&](const std::string & name) {
        Download d;
        static_cast<MarketJob &>(d) = job;
        d.as = name;
        int found = 0;
        for (const auto & x : view_.downloads) {
            found = x.state != DownloadState::done && !same(x, job) && x.dir == job.dir && x.as == name ? 1 : found;
        }
        std::error_code ec;
        std::vector<std::string> dirs = place_.model_dirs;
        dirs.push_back(job.dir);
        for (const auto & dir : dirs) {
            d.dir = dir, d.kind = Kind::model;
            if (std::filesystem::exists(d.path() + "/model.gguf", ec)) {
                std::string from, hash;
                std::ifstream in(d.path() + "/" + kOrigin);
                // One without the note was made by hand from a file with this name.
                found = std::getline(in, from) && std::getline(in, hash) && hash != job.sha256 ? std::max(found, 1) : 2;
            }
            d.kind = Kind::file;
            if (const uint64_t bytes = std::filesystem::file_size(d.path(), ec); !ec) {
                found = bytes != job.bytes ? std::max(found, 1) : 2;
            }
        }
        return found;
    };
    const std::string name = telling_name(job.repo, job.file), longer = name + "-" + job.repo.substr(0, job.repo.find('/'));
    const int first = taken(name);
    job.as = first == 1 ? longer : name;
    return first == 0 || (first == 1 && taken(longer) == 0);
}

bool Market::enqueue(const MarketJob & wanted) {
    const double free = place_.room ? place_.room(wanted.dir) : -1;
    std::lock_guard<std::mutex> lock(mutex_);
    MarketJob job = wanted;
    const bool fresh = choose_name(job);
    Download d;
    static_cast<MarketJob &>(d) = job;
    for (const auto & x : view_.downloads) {
        if (x.repo == job.repo && x.file == job.file && x.state != DownloadState::done) {
            view_.note = d.name() + " is in Downloads already";
            return false;
        }
    }
    if (!fresh) {
        view_.note = d.name() + " is in the library already";
        return false;
    }
    // Room for all of it and 1 GiB to spare, so a download never fills a drive (a full /data upsets the system, not only
    // this app).
    uint64_t need = job.bytes + (job.kind == Kind::model && need_table() ? kTableBytes : 0);
    for (const auto & p : job.parts) {
        need += job.kind == Kind::model ? 0 : p.bytes;
    }
    if (free >= 0 && free < need / kGiB + 1.0) {
        char text[300];
        std::snprintf(text, sizeof(text), "Not enough space: %s needs %.1f GiB and 1 GiB spare, %s has %.1f GiB free", d.name().c_str(),
                      need / kGiB, job.dir.c_str(), free);
        view_.note = text;
        std::printf("veyra: download %s/%s: %s\n", job.repo.c_str(), job.file.c_str(), text);
        return false;
    }
    add(job);
    view_.table_bytes = job.kind == Kind::model ? 0 : view_.table_bytes;  // it comes along
    view_.note = d.name() + " added to Downloads";
    save_queue();
    work();
    return true;
}

void Market::pause(int i) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (i < 0 || i >= (int) view_.downloads.size()) {
        return;
    }
    Download & d = view_.downloads[(size_t) i];
    if (d.state == DownloadState::running || d.state == DownloadState::retrying) {
        stop_ = 1;  // the worker marks it paused
    } else if (d.state == DownloadState::queued) {
        d.state = DownloadState::paused;
        save_queue();
    }
}

void Market::resume(int i) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (i < 0 || i >= (int) view_.downloads.size()) {
        return;
    }
    Download & d = view_.downloads[(size_t) i];
    if (d.state == DownloadState::paused || d.state == DownloadState::failed) {
        d.state = DownloadState::queued;
        d.attempt = 0;
        d.note.clear();
        save_queue();
        work();
    }
}

void Market::remove(int i) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (i < 0 || i >= (int) view_.downloads.size()) {
        return;
    }
    const Download d = view_.downloads[(size_t) i];
    if (d.state == DownloadState::running || d.state == DownloadState::retrying) {
        stop_ = 2;  // the worker deletes what has come, and the entry
        return;
    }
    if (d.state != DownloadState::done && d.kind != Kind::unknown) {
        vy_pack_forget(d.path().c_str(), pack_kind(d.kind));
    }
    view_.downloads.erase(view_.downloads.begin() + i);
    save_queue();
}

void Market::worker() {
    for (;;) {
        Download d;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = std::find_if(view_.downloads.begin(), view_.downloads.end(), [](const Download & x) { return x.state == DownloadState::queued; });
            if (it == view_.downloads.end()) {
                working_ = false;
                return;
            }
            it->state = DownloadState::running;
            it->note.clear();
            d = *it;
            stop_ = 0;
        }
        try {
            if (settle(d)) {
                fetch(d);
            }
        } catch (const std::bad_alloc &) {
            d.state = DownloadState::failed;
            d.note = "Failed: there is not enough memory beside the model";
        }
        std::printf("veyra: download %s/%s: %s\n", d.repo.c_str(), d.file.c_str(), d.note.empty() ? "cancelled" : d.note.c_str());
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = std::find_if(view_.downloads.begin(), view_.downloads.end(), [&](const Download & x) { return same(x, d); });
        if (it != view_.downloads.end()) {
            if (stop_ == 2) {
                view_.downloads.erase(it);
            } else {
                *it = d;
            }
        }
        if (d.state == DownloadState::done) {
            ++view_.saved;
            view_.note = d.note;
        }
        stop_ = 0;
        save_queue();
    }
}

// Reads the header if nobody has yet, and queues what else is needed: the n-grams, or the other parts.
bool Market::settle(Download & d) {
    const auto fail = [&](const std::string & why) {
        d.state = stop_ == 1 ? DownloadState::paused : DownloadState::failed;
        d.note = stop_ == 1 ? "Paused" : stop_ == 2 ? "" : "Failed: " + why;
        return false;
    };
    if (d.bytes == 0) {
        return fail("the repository does not give this file's size");
    }
    if (d.kind == Kind::unknown || d.repo.empty()) {
        Head head(d.bytes);
        std::string error;
        const auto start = Clock::now();
        const FetchSink take = [&](const char * p, size_t n) { return head.take(p, n); };
        const auto tick = [&](StreamStatus & s) { s.connections = loaded_ ? 4 : 8; return stop_ == 0 && since(start) < 300; };
        const uint64_t most = std::min(d.bytes, kLongestHeader);
        if (d.repo.empty()) {
            file_stream(d.file, 0, most, take, tick, &error);
        } else {
            https_stream(address(d.repo, d.file), 0, most, take, tick, &error, 1u << 20);
        }
        head.end();
        if (stop_ != 0 || head.look == 0) {
            return fail(!error.empty() ? error : "no answer from Hugging Face in five minutes");
        }
        d.kind = head.kind();
        if (d.kind == Kind::model && head.look < 0) {
            return fail(head.why);
        }
        if (d.repo.empty() && d.kind != Kind::model) {
            return fail("it is not a Qwen4 with experts, so there is nothing to take apart");
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const std::vector<MarketPart> parts = std::exchange(d.parts, {});
    for (auto & x : view_.downloads) {
        if (same(x, d)) {
            x = d;
        }
    }
    for (const auto & p : parts) {
        const MarketJob job = { d.repo, p.name, p.sha256, d.dir, p.bytes, Kind::file, {}, d.as };
        if (d.kind == Kind::file && std::none_of(view_.downloads.begin(), view_.downloads.end(), [&](const Download & x) { return same(x, job); })) {
            add(job);
        }
    }
    if (d.kind == Kind::model && need_table()) {
        add({ kTableRepo, kTableFile, kTableHash, d.dir, kTableBytes, Kind::table, {} });
    }
    save_queue();
    return true;
}

// Several connections, whose bytes go to their last places in the order of the file (vy_pack.c). What a restart keeps is
// written down every 512 MiB. The SHA-256 is known when the last byte is there, so nothing is read again.
void Market::fetch(Download & d) {
    constexpr uint64_t kKeep = 512u << 20;
    constexpr double   kPatience = 15 * 60;  // seconds without a byte
    const auto fail = [&](const std::string & why) {
        d.state = DownloadState::failed;
        d.note = "Failed: " + why;
    };
    const auto publish = [&](bool save) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & x : view_.downloads) {
            if (same(x, d)) {
                x = d;
            }
        }
        if (save) {
            save_queue();
        }
    };
    std::error_code ec;
    std::filesystem::create_directories(d.dir, ec);
    const std::string path = d.path();
    std::string tag = !d.sha256.empty() ? d.sha256 : d.repo + "/" + d.file;
    tag.erase(0, tag.size() - std::min<size_t>(tag.size(), 95));
    char why[VY_PACK_WHY] = "";
    vy_pack_how how = {};
    how.kind = pack_kind(d.kind), how.file_bytes = d.bytes, how.tag = tag.c_str(), how.threads = loaded_ ? 1 : 3;
    how.layers = !loaded_;  // 350 MiB
    vy_pack * pack = vy_pack_open(path.c_str(), &how, why);
    if (!pack) {
        return fail(why);
    }
    const uint64_t from = vy_pack_done(pack);
    d.done = d.resume = from;
    uint64_t need = d.bytes - from;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto & x : view_.downloads) {
            const bool with = d.kind == Kind::model && x.kind == Kind::table && x.dir == d.dir && x.state != DownloadState::done;
            need += with ? x.bytes - std::min(x.resume, x.bytes) : 0;
        }
    }
    if (const double free = place_.room ? place_.room(d.dir) : -1; free >= 0 && free < need / kGiB + 1) {
        vy_pack_close(pack, VY_PACK_LATER);
        char text[160];
        std::snprintf(text, sizeof(text), "it needs %.1f GiB and 1 GiB spare, and the drive has %.1f GiB free", need / kGiB, free);
        return fail(text);
    }

    bool     patient = true;
    uint64_t kept = from, seen = 0, window_bytes = 0;
    auto     progress = Clock::now(), window = progress, shown = progress - std::chrono::seconds(9);
    const FetchSink take = [&](const char * p, size_t n) {
        if (!vy_pack_bytes(pack, p, n)) {
            return false;
        }
        if (vy_pack_done(pack) - kept >= kKeep) {
            if (!vy_pack_keep(pack)) {
                return false;
            }
            kept = vy_pack_done(pack);
            d.resume = vy_pack_kept(pack);
            publish(true);
        }
        return true;
    };
    const auto tick = [&](StreamStatus & s) {
        // Each connection brings about 2 MB/s from a server 100 ms away: the console's sockets hold no more.
        s.connections = loaded_ ? 4 : 32;
        progress = s.received != seen ? Clock::now() : progress;
        seen = s.received;
        patient = since(progress) < kPatience;
        if (const double t = since(window); t >= 3) {
            d.mbps = (double) (s.received - window_bytes) / 1e6 / t;
            window = Clock::now(), window_bytes = s.received;
        }
        if (since(shown) >= 1) {
            shown = Clock::now();
            d.done = from + s.received;
            d.attempt = s.failures;
            d.state = s.waiting ? DownloadState::retrying : DownloadState::running;
            d.note = s.waiting ? "Trying again: " + s.error : "";
            publish(false);
        }
        return stop_ == 0 && patient;
    };
    std::string error;
    const bool ok = d.repo.empty() ? file_stream(d.file, from, d.bytes, take, tick, &error)
                                   : https_stream(address(d.repo, d.file), from, d.bytes, take, tick, &error, loaded_ ? 4u << 20 : 8u << 20);
    const std::string broke = vy_pack_why(pack);
    d.mbps = 0;
    if (!ok) {
        if (stop_ == 2) {
            vy_pack_close(pack, VY_PACK_FORGET);
            d.note.clear();
            return;
        }
        d.resume = d.done = broke.empty() && vy_pack_keep(pack) ? vy_pack_kept(pack) : d.resume;
        vy_pack_close(pack, VY_PACK_LATER);
        if (stop_ == 1) {
            d.state = DownloadState::paused, d.note = "Paused";
            return;
        }
        return fail(!broke.empty() ? broke : !patient ? "nothing came for 15 minutes" : error.empty() ? "it stopped" : error);
    }
    uint8_t digest[32];
    char    hex[65] = "";
    for (int i = 0; vy_pack_hash(pack, digest) && i < 32; i++) {
        std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    }
    if (!d.sha256.empty() && d.sha256 != hex) {
        vy_pack_close(pack, VY_PACK_FORGET);
        d.resume = d.done = 0;
        return fail("the checksum does not match, so it has to start anew");
    }
    if (!vy_pack_close(pack, VY_PACK_READY)) {
        return fail("cannot finish " + path);
    }
    if (d.kind == Kind::model && !d.repo.empty()) {
        std::ofstream(path + "/" + kOrigin) << d.repo << "/" << d.file << "\n" << d.sha256 << "\n";
    }
    d.state = DownloadState::done;
    d.done = d.resume = d.bytes;
    d.note = d.kind == Kind::table ? "The table of n-grams is there"
           : d.kind == Kind::file  ? "Saved to " + path
           : d.name() + " is in the library" + (d.repo.empty() ? ". " + base_name(d.file) + " is not needed any more" : "");
}

}  // namespace veyra
