// The chat on the TV: a client of the server in this same app, over loopback, and the conversations it keeps.
// A conversation is one JSON file. Nothing leaves the console.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "screen/chat_view.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace veyra {

class Chat {
  public:
    ~Chat();
    // Reads the saved conversations of `folder` and makes it if it is missing.
    void start(std::string folder, int port);
    void set_key(std::string key);

    void send(const std::string & text, bool thinking);
    void stop();                        // the answer being written; what came stays
    void fresh();                       // an empty conversation, saved with its first message
    void open(const std::string & id);
    void remove(const std::string & id);

    ChatView view() const;
    unsigned version() const { return version_; }  // changes whenever view() would

  private:
    void answer(std::string body, std::string key);
    void save_locked();
    std::string path(const std::string & id) const { return folder_ + "/" + id + ".json"; }

    mutable std::mutex mutex_;
    ChatView    view_;
    std::string folder_, key_;
    int         port_ = 8081, socket_ = -1;
    bool        stopped_ = false;
    std::atomic<unsigned> version_{ 1 };
    std::thread worker_;
};

}  // namespace veyra
