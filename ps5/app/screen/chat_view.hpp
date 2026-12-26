// What the screen knows about the chat: the open conversation and the list of saved ones.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace veyra {

struct ChatMessage {
    std::string role;      // "user" or "assistant"
    std::string text;
    std::string thinking;
    std::string error;     // why an answer ended early, or empty
    int         tokens = 0;
    float       tps = 0;   // measured by this app, first to last piece
    bool        done = true;
};

struct ChatHead {
    std::string id, title;
    long long   when = 0;  // seconds since 1970
    int         messages = 0;
};

struct ChatView {
    std::string id, title;
    std::vector<ChatMessage> messages;
    std::vector<ChatHead>    history;  // newest first
    bool        busy = false;
    bool        compacting = false;  // the model is summing up what came before
    int         summed_up = 0;       // this many messages, from the first, reach the model as a summary only
};

}  // namespace veyra
