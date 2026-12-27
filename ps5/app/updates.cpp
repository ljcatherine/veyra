// SPDX-License-Identifier: GPL-3.0-or-later
#include "updates.hpp"

#include "fetch.hpp"
#include "json_pick.hpp"
#include "version.hpp"

#include <array>
#include <cstdio>
#include <thread>

namespace veyra {

std::string newer_version(const std::string & answer, const std::string & ours) {
    const std::string v = pick(nlohmann::json::parse(answer, nullptr, false), "version", std::string());
    // It goes to the screen: only what a version is made of.
    if (v.size() >= 16 || v.find_first_not_of("0123456789.") != std::string::npos) return {};
    std::array<int, 3> theirs{}, here{};
    const auto parts = [](const std::string & s, std::array<int, 3> & n) { return std::sscanf(s.c_str(), "%d.%d.%d", &n[0], &n[1], &n[2]) >= 2; };
    return parts(v, theirs) && parts(ours, here) && theirs > here ? v : std::string();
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
        const FetchResult r = https_get(kNewest, [&](const char * p, size_t n) { answer.append(p, n); return answer.size() < 1 << 20; });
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
