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
    void set_context(int tokens);       // of the model that is loaded; 0 if there is none

    void send(const std::string & text, bool thinking);
    void stop();                        // the answer being written; what came stays
    void fresh();                       // an empty conversation, saved with its first message
    void open(const std::string & id);
    void remove(const std::string & id);

    ChatView view() const;
    unsigned version() const { return version_; }  // changes whenever view() would

  private:
    struct Reply { std::string text, thinking, error; int tokens = 0, prompt = 0; float tps = 0; bool whole = false; };
    // One request to the server. `live` shows the text in the last message while it arrives.
    Reply ask(const std::string & body, bool live);
    void  work(bool thinking);
    void  compact(size_t end);
    std::string body_locked(size_t from, size_t end, bool thinking, const std::string & extra, int longest, size_t answers = 0) const;
    int   guess_locked(size_t from, size_t end) const;
    void  save_locked();
    std::string path(const std::string & id) const { return folder_ + "/" + id + ".json"; }

    mutable std::mutex mutex_;
    ChatView    view_;
    std::string folder_, key_;
    std::string summary_;               // of the first view_.summed_up messages
    int         context_ = 0, used_ = 0;  // tokens: what fits, and what the conversation took at its last answer
    int         port_ = 8081, socket_ = -1;
    bool        stopped_ = false;
    std::atomic<unsigned> version_{ 1 };
    std::thread worker_;
};

}  // namespace veyra
