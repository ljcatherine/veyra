// Is there a newer Veyra? Asked only if the user wants to be told: when the app starts and once a day, at GitHub, which
// gets the bare request and nothing else.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <mutex>
#include <string>

namespace veyra {

// The version, such as "1.3.0", that GitHub's answer names, if it is newer than `ours`; else empty.
std::string newer_version(const std::string & answer, const std::string & ours);

class Updates {
  public:
    void tick(bool wanted, double now);  // often, with the seconds of any clock; the asking has a thread of its own
    std::string newer();                 // "1.3.0", or empty
  private:
    std::mutex        mutex_;
    std::string       newer_;
    std::atomic<bool> asking_{ false }, failed_{ false };
    double            next_ = 0;
};

}  // namespace veyra
