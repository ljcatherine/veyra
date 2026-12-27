// SPDX-License-Identifier: GPL-3.0-or-later
#include "manage.hpp"

#include "control.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>

namespace veyra {

namespace {

using nlohmann::json;

std::string text_of(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }
Manage::Reply error(int code, const std::string & why) { return { code, text_of({ { "error", why } }) }; }

// "owner/name", as Hugging Face writes it: it becomes part of an address.
bool is_repo(const std::string & s) {
    const size_t slash = s.find('/');
    return s.size() <= 200 && slash != std::string::npos && slash > 0 && slash + 1 < s.size() && s.find('/', slash + 1) == std::string::npos &&
           s.find("..") == std::string::npos && std::all_of(s.begin(), s.end(), [](unsigned char c) {
               return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '/';
           });
}

bool number(const std::string & s, uint32_t least, uint32_t most, uint32_t * out) {
    if (s.empty() || s.size() > 9 || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return c >= '0' && c <= '9'; })) return false;
    const unsigned long v = std::stoul(s);
    if (v < least || v > most) return false;
    *out = (uint32_t) v;
    return true;
}

bool on_off(const std::string & s, bool * out) {
    if (s != "on" && s != "off" && s != "true" && s != "false") return false;
    *out = s == "on" || s == "true";
    return true;
}

const char * name_of(DownloadState s) {
    switch (s) {
        case DownloadState::queued: return "queued";
        case DownloadState::running: return "running";
        case DownloadState::retrying: return "retrying";
        case DownloadState::paused: return "paused";
        case DownloadState::failed: return "failed";
        case DownloadState::done: return "done";
    }
    return "unknown";
}

}  // namespace

std::map<std::string, std::string> Manage::fields(const std::string & query) {
    const auto plain = [](const std::string & s) {
        std::string out;
        for (size_t i = 0; i < s.size(); i++) {
            const auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
            if (s[i] == '%' && i + 2 < s.size() && hex(s[i + 1]) >= 0 && hex(s[i + 2]) >= 0) {
                out += (char) (hex(s[i + 1]) * 16 + hex(s[i + 2]));
                i += 2;
            } else {
                out += s[i] == '+' ? ' ' : s[i];
            }
        }
        return out;
    };
    std::map<std::string, std::string> all;
    for (size_t at = 0; at < query.size();) {
        const size_t end = std::min(query.find('&', at), query.size());
        const std::string one = query.substr(at, end - at);
        const size_t eq = one.find('=');
        if (!one.empty()) all[plain(one.substr(0, eq))] = eq == std::string::npos ? std::string() : plain(one.substr(eq + 1));
        at = end + 1;
    }
    return all;
}

void Manage::publish(const Settings & now, const std::vector<ModelRow> & rows) {
    std::lock_guard<std::mutex> lock(mutex_);
    settings_ = now, rows_ = rows;
}

std::optional<Settings> Manage::take_settings() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto w = wanted_;
    wanted_.reset();
    return w;
}
bool Manage::take_rescan() { std::lock_guard<std::mutex> lock(mutex_); return std::exchange(rescan_, false); }
bool Manage::take_quit() { std::lock_guard<std::mutex> lock(mutex_); return std::exchange(quit_, false); }
bool Manage::take_forget() { std::lock_guard<std::mutex> lock(mutex_); return std::exchange(forget_, false); }
std::string Manage::take_delete() { std::lock_guard<std::mutex> lock(mutex_); return std::exchange(delete_, {}); }

std::string Manage::settings_json() const {
    const Settings & s = wanted_ ? *wanted_ : settings_;
    return text_of({ { "longest_context", s.ctx_cap }, { "kv_type", s.kv_type }, { "drafts", s.drafts }, { "tools", s.tools },
                     { "scratch_limit_gib", s.scratch_limit_gib }, { "kept_texts_gib", s.kept_texts_gib }, { "auto_load", s.auto_load },
                     { "default_model", s.default_model.empty() ? std::string() : Control::model_id(s.default_model) } });
}

Manage::Reply Manage::change_settings(const std::map<std::string, std::string> & with) {
    std::lock_guard<std::mutex> lock(mutex_);
    Settings s = wanted_ ? *wanted_ : settings_;
    for (const auto & [name, value] : with) {
        bool ok = true;
        if (name == "longest_context") ok = number(value, 4096, 524288, &s.ctx_cap);
        else if (name == "scratch_limit_gib") ok = number(value, 1, 1024, &s.scratch_limit_gib);
        else if (name == "kept_texts_gib") ok = number(value, 0, 1024, &s.kept_texts_gib);
        else if (name == "drafts") ok = on_off(value, &s.drafts);
        else if (name == "tools") ok = on_off(value, &s.tools);
        else if (name == "auto_load") ok = on_off(value, &s.auto_load);
        else if (name == "kv_type") ok = value == "auto" || value == "f16" || value == "q8_0" || value == "q4_0", s.kv_type = value;
        else if (name == "default_model") {
            // By its id, like everything here: a caller never names a path.
            const auto row = std::find_if(rows_.begin(), rows_.end(), [&](const ModelRow & r) { return Control::model_id(r.file) == value; });
            ok = value.empty() || row != rows_.end();
            if (ok) s.default_model = value.empty() ? std::string() : row->file;
        } else {
            return error(400, "there is no setting " + name);
        }
        if (!ok) return error(400, "not a value for " + name);
    }
    wanted_ = s;
    return { 200, settings_json() };
}

std::optional<Manage::Reply> Manage::handle(const std::string & method, const std::string & path, const std::string & query) {
    const std::string base = "/v1/control/";
    if (path.rfind(base, 0) != 0) return std::nullopt;
    const std::string what = path.substr(base.size());
    const auto with = fields(query);
    const auto field = [&](const char * name) { const auto it = with.find(name); return it == with.end() ? std::string() : it->second; };

    if (what == "settings") {
        if (method == "POST") return change_settings(with);
        std::lock_guard<std::mutex> lock(mutex_);
        return Reply{ 200, settings_json() };
    }
    if (what == "quit" && method == "POST") {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
        return Reply{ 202, "{\"status\":\"closing\"}" };
    }
    if (what == "texts/delete" && method == "POST") {
        std::lock_guard<std::mutex> lock(mutex_);
        forget_ = true;
        return Reply{ 202, "{\"status\":\"deleting\"}" };
    }
    if (what == "models/rescan" && method == "POST") {
        std::lock_guard<std::mutex> lock(mutex_);
        rescan_ = true;
        return Reply{ 202, "{\"status\":\"reading the models\"}" };
    }
    if (what.rfind("models/", 0) == 0 && method == "POST" && (what.ends_with("/pack") || what.ends_with("/delete"))) {
        ModelRow row;
        std::string dir;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const std::string id = what.substr(7, what.rfind('/') - 7);
            const auto it = std::find_if(rows_.begin(), rows_.end(), [&](const ModelRow & r) { return Control::model_id(r.file) == id; });
            if (it == rows_.end()) return error(404, "there is no such model");
            row = *it, dir = settings_.download_dir;
            if (what.ends_with("/delete")) {
                if (row.current) return error(409, "this model is loaded. Unload it first");
                if (!row.own) return error(409, "it is not in a folder of Veyra's: only you can delete it");
                delete_ = row.file;
                return Reply{ 202, "{\"status\":\"deleting\"}" };
            }
        }
        if (!row.whole) return error(409, "only a Qwen4 in one file has to be taken apart");
        return market_.enqueue({ "", row.file, "", dir, row.file_bytes, Kind::unknown, {} }) ? Reply{ 202, "{\"status\":\"queued\"}" } : error(409, market_.snapshot().note);
    }
    if (what == "market" && method == "GET") {
        std::string why;
        json out;
        if (const std::string repo = field("repo"); !repo.empty()) {
            if (!is_repo(repo)) return error(400, "a repository looks like owner/name");
            out = { { "repo", repo }, { "files", json::array() } };
            for (const auto & f : market_.files_with_speed(repo, &why)) {
                out["files"].push_back({ { "name", f.name }, { "bytes", f.all_bytes() }, { "too_big", f.fits == 0 }, { "best", f.best } });
                if (f.speed > 0) out["files"].back()["tokens_per_second"] = std::lround(f.speed);
                else if (!f.plan.empty()) out["files"].back()["note"] = f.plan;
            }
        } else {
            out = { { "repos", json::array() } };
            for (const auto & r : market_.find(field("search"), &why)) out["repos"].push_back({ { "repo", r.id }, { "downloads", r.downloads } });
        }
        return why.empty() ? Reply{ 200, text_of(out) } : error(503, why);
    }
    if (what == "downloads" && method == "GET") {
        json list = json::array();
        const auto view = market_.snapshot();
        for (size_t i = 0; i < view.downloads.size(); i++) {
            const Download & d = view.downloads[i];
            // Whole numbers only: see docs/JSON-NUMERIC-CRASH.md.
            list.push_back({ { "number", i }, { "repo", d.repo }, { "file", d.file }, { "name", d.name() }, { "state", name_of(d.state) }, { "bytes", d.bytes },
                             { "done", d.done }, { "bytes_per_second", (uint64_t) std::max(0.0, d.mbps * 1e6) }, { "note", d.note } });
        }
        return Reply{ 200, text_of({ { "downloads", list } }) };
    }
    if (what == "downloads" && method == "POST") {
        const std::string repo = field("repo"), file = field("file");
        if (!is_repo(repo)) return error(400, "a repository looks like owner/name");
        std::string why, dir;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            dir = settings_.download_dir;
        }
        // Only a file the repository lists, so that a name never becomes a path.
        for (const auto & f : market_.files_of(repo, &why)) {
            if (f.name != file) continue;
            return market_.enqueue({ repo, f.name, f.sha256, dir, f.bytes, f.kind, f.parts }) ? Reply{ 202, "{\"status\":\"queued\"}" } : error(409, market_.snapshot().note);
        }
        return why.empty() ? error(404, "the repository has no such GGUF file") : error(503, why);
    }
    if (what.rfind("downloads/", 0) == 0 && method == "POST") {
        const std::string rest = what.substr(10);
        const size_t slash = rest.find('/');
        uint32_t i = 0;
        const std::string todo = slash == std::string::npos ? std::string() : rest.substr(slash + 1);
        if ((todo != "pause" && todo != "resume" && todo != "remove") || !number(rest.substr(0, slash), 0, 9999, &i)) return std::nullopt;
        if (i >= market_.snapshot().downloads.size()) return error(404, "there is no such download");
        if (todo == "pause") market_.pause((int) i);
        else if (todo == "resume") market_.resume((int) i);
        else market_.remove((int) i);
        return Reply{ 202, "{\"status\":\"" + todo + "\"}" };
    }
    return std::nullopt;
}

}  // namespace veyra
