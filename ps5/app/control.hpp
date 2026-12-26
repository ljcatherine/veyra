// The opt-in model control API. The console serves the model
// on port 8081 and uses its established restart flow for a model switch.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "stats.hpp"
#include <array>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace veyra {
class Control {
  public:
    Control() = default;
    ~Control();
    Control(const Control &) = delete;
    Control & operator=(const Control &) = delete;

    // Disabled unless a strong operator-provisioned token exists. Loopback is
    // the default; the LAN opt-in marker enables access from a private gateway.
    bool start(const std::string & token_file, bool allow_lan, unsigned short port = 8082);
    // The same with the server's own API key as the token.
    bool start_with_key(const std::string & key, bool allow_lan, unsigned short port = 8082);
    void stop();
    // Call before start(). The logs endpoint reads these two files and no others.
    void set_log_files(std::string app, std::string llama);
    // Call before start(). Asked for every path this class does not know, once the token was right. Nothing: 404.
    using More = std::function<std::optional<std::pair<int, std::string>>(const std::string & method, const std::string & path, const std::string & query)>;
    void set_more(More more) { more_ = std::move(more); }
    unsigned short port() const;
    void publish(const Live & live, const std::vector<ModelRow> & models);
    std::optional<std::string> take_request(); // "none" to unload, model path to load
    void mark_restart_failed(); // LoadExec returned instead of replacing the process

    static std::string model_id(const std::string & path);
  private:
    bool listen_on(const std::array<unsigned char, 32> & token_hash, bool allow_lan, unsigned short port);
    void serve();
    void handle(int fd);
    mutable std::mutex mutex_;
    std::array<unsigned char, 32> token_hash_{};
    Live live_;
    std::vector<ModelRow> models_;
    std::string app_log_, llama_log_;
    More more_;
    std::optional<std::string> pending_;
    bool switching_ = false;
    bool restart_failed_ = false;
    std::atomic<bool> stopped_{true};
    int listener_ = -1;
    unsigned short port_ = 0;
    std::thread thread_;
};
} // namespace veyra
