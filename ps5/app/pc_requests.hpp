// Requests from a computer (ps5/tools/veyra_ps5.py): small files in the app's folder, each with one line.
//
// They are looked for on a thread of their own. The drive can take seconds to answer while a model is being written, and
// the screen must not wait for it.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>

namespace veyra {

class PcRequests {
  public:
    ~PcRequests() {
        stop_ = true;
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    void start(std::string folder) {
        folder_ = std::move(folder);
        thread_ = std::thread([this] {
            while (!stop_) {
                for (size_t i = 0; i < kNames.size(); i++) {
                    look(i);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
        });
    }

    // The line of a request that has come, "-" if it is empty. Nothing if none has.
    std::string take(std::string_view name) {
        const std::lock_guard lock(mu_);
        for (size_t i = 0; i < kNames.size(); i++) {
            if (kNames[i] == name) {
                return std::exchange(lines_[i], {});
            }
        }
        return {};
    }

  private:
    static constexpr std::array<std::string_view, 12> kNames = { "quit", "press", "screenshot", "load", "unload", "debug-report", "say", "fetch", "bench-write", "bench-log", "search", "pace" };

    // Reads and removes a file, unless the last request of this name still waits.
    void look(size_t i) {
        {
            const std::lock_guard lock(mu_);
            if (!lines_[i].empty()) {
                return;
            }
        }
        const std::string path = folder_ + "/" + std::string(kNames[i]);
        if (access(path.c_str(), F_OK) != 0) {
            return;
        }
        std::string line;
        std::getline(std::ifstream(path), line);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        unlink(path.c_str());
        const std::lock_guard lock(mu_);
        lines_[i] = line.empty() ? "-" : line;
    }

    std::string                              folder_;
    std::array<std::string, kNames.size()>   lines_;
    std::mutex                               mu_;
    std::atomic<bool>                        stop_ = false;
    std::thread                              thread_;
};

}  // namespace veyra
