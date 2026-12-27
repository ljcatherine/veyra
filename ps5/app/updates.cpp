// SPDX-License-Identifier: GPL-3.0-or-later
#include "updates.hpp"

#include "fetch.hpp"
#include "version.hpp"
#include "vy_newer.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <thread>

namespace veyra {

std::string newer_version(const std::string & answer, const std::string & ours) {
    const auto j = nlohmann::json::parse(answer, nullptr, false);
    if (!j.is_object() || !j.contains("tag_name") || !j["tag_name"].is_string()) return {};
    std::string v = j["tag_name"].get<std::string>();
    if (!v.empty() && v[0] == 'v') v.erase(0, 1);
    // It goes to the screen: only what a version is made of.
    return v.size() < 16 && v.find_first_not_of("0123456789.") == std::string::npos && vy_newer(v.c_str(), ours.c_str()) ? v : std::string();
}

void Updates::tick(bool wanted, double now) {
    if (!wanted) {
        std::lock_guard<std::mutex> lock(mutex_);
        newer_.clear(), next_ = 0;
        return;
    }
    if (failed_.exchange(false)) next_ = now + 3600;
    if (now < next_ || asking_.exchange(true)) return;
    next_ = now + 24 * 3600;
    std::thread([this] {
        std::string answer;
        const FetchResult r = https_get(VY_NEWEST_VERSION, [&](const char * p, size_t n) { answer.append(p, n); return answer.size() < 1 << 20; });
        const std::string v = newer_version(answer, VEYRA_APP_VERSION);
        if (!r.error.empty()) std::printf("veyra: no answer about new versions: %s\n", r.error.c_str()), failed_ = true;
        else std::printf("veyra: %s\n", v.empty() ? "this is the newest version" : ("version " + v + " is out").c_str());
        {
            std::lock_guard<std::mutex> lock(mutex_);
            newer_ = v;
        }
        asking_ = false;
    }).detach();
}

std::string Updates::newer() {
    std::lock_guard<std::mutex> lock(mutex_);
    return newer_;
}

}  // namespace veyra
