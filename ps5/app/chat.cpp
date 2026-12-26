// SPDX-License-Identifier: GPL-3.0-or-later
#include "chat.hpp"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <dirent.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>

namespace veyra {
namespace {

using nlohmann::json;

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The start of a text as a title: one line, cut between two characters.
std::string title_of(const std::string & text) {
    std::string t = text.substr(0, text.find('\n'));
    if (t.size() > 80) {
        size_t end = 80;
        while (end && ((unsigned char) t[end] & 0xC0) == 0x80) end--;
        t.resize(end);
    }
    return t;
}

bool only_id(const std::string & s) {  // ids become file names
    return !s.empty() && s.size() < 40 && s.find_first_not_of("0123456789-") == std::string::npos;
}

std::string text_of(const json & j, const char * key) {
    const auto it = j.find(key);
    return it != j.end() && it->is_string() ? it->get<std::string>() : std::string();
}

// The lines of an HTTP body as they arrive, with or without "Transfer-Encoding: chunked".
class Body {
  public:
    explicit Body(std::function<void(const std::string &)> line) : line_(std::move(line)) {}
    int  status = 0;
    std::string rest;  // of the body, what is not a whole line yet
    void add(const char * p, size_t n) {
        for (size_t i = 0; i < n; i++) take(p[i]);
    }

  private:
    void take(char c) {
        if (head_) {
            text_ += c;
            if (text_.size() < 4 || text_.compare(text_.size() - 4, 4, "\r\n\r\n") != 0) return;
            const size_t sp = text_.find(' ');
            status = sp == std::string::npos ? 0 : std::atoi(text_.c_str() + sp);
            std::transform(text_.begin(), text_.end(), text_.begin(), [](unsigned char ch) { return (char) std::tolower(ch); });
            chunked_ = text_.find("\r\ntransfer-encoding: chunked") != std::string::npos;
            head_ = false, text_.clear();
        } else if (chunked_ && !left_) {  // the size of the next piece
            if (c != '\n') { text_ += c; return; }
            left_ = std::strtoul(text_.c_str(), nullptr, 16), text_.clear();  // an empty line before it reads as 0
        } else {
            if (chunked_) left_--;
            if (c == '\n') line_(rest), rest.clear();
            else if (c != '\r') rest += c;
        }
    }
    std::function<void(const std::string &)> line_;
    std::string   text_;
    bool          head_ = true, chunked_ = false;
    unsigned long left_ = 0;
};

}  // namespace

Chat::~Chat() {
    stop();
    if (worker_.joinable()) worker_.join();
}

void Chat::start(std::string folder, int port) {
    std::vector<ChatHead> found;
    mkdir(folder.c_str(), 0777);
    if (DIR * d = opendir(folder.c_str())) {
        while (const dirent * e = readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() < 6 || name.compare(name.size() - 5, 5, ".json") != 0) continue;
            ChatHead h;
            h.id = name.substr(0, name.size() - 5);
            std::ifstream in(folder + "/" + name);
            const json j = json::parse(in, nullptr, false);
            if (!only_id(h.id) || !j.is_object() || !j.contains("messages") || !j["messages"].is_array()) continue;  // not ours: left alone
            h.title = text_of(j, "title");
            h.when = j.contains("when") && j["when"].is_number_integer() ? j["when"].get<long long>() : 0;
            h.messages = (int) j["messages"].size();
            found.push_back(std::move(h));
        }
        closedir(d);
    }
    std::sort(found.begin(), found.end(), [](const ChatHead & a, const ChatHead & b) { return a.when > b.when; });
    std::lock_guard<std::mutex> lock(mutex_);
    folder_ = std::move(folder), port_ = port, view_.history = std::move(found);
    version_++;
}

void Chat::set_key(std::string key) {
    std::lock_guard<std::mutex> lock(mutex_);
    key_ = std::move(key);
}

ChatView Chat::view() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return view_;
}

void Chat::fresh() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (view_.busy) return;
    view_.id.clear(), view_.title.clear(), view_.messages.clear();
    version_++;
}

void Chat::open(const std::string & id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (view_.busy || !only_id(id)) return;
    std::ifstream in(path(id));
    const json j = json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains("messages")) return;
    view_.id = id, view_.title = text_of(j, "title"), view_.messages.clear();
    for (const json & m : j["messages"]) {
        if (!m.is_object()) continue;
        ChatMessage out;
        out.role = text_of(m, "role"), out.text = text_of(m, "text"), out.thinking = text_of(m, "thinking"), out.error = text_of(m, "error");
        if (m.contains("tokens") && m["tokens"].is_number()) out.tokens = m["tokens"].get<int>();
        if (m.contains("tps") && m["tps"].is_number()) out.tps = m["tps"].get<float>();
        view_.messages.push_back(std::move(out));
    }
    version_++;
}

void Chat::remove(const std::string & id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!only_id(id) || (view_.busy && view_.id == id)) return;
    unlink(path(id).c_str());
    std::erase_if(view_.history, [&](const ChatHead & h) { return h.id == id; });
    if (view_.id == id) view_.id.clear(), view_.title.clear(), view_.messages.clear();
    version_++;
}

// Under the mutex. Written beside the old file and renamed, so that a console that is switched off keeps one of the two.
void Chat::save_locked() {
    json j = { { "id", view_.id }, { "title", view_.title }, { "when", (long long) std::time(nullptr) }, { "messages", json::array() } };
    for (const auto & m : view_.messages)
        j["messages"].push_back({ { "role", m.role }, { "text", m.text }, { "thinking", m.thinking }, { "error", m.error }, { "tokens", m.tokens }, { "tps", m.tps } });
    const std::string to = path(view_.id), part = to + ".part";
    std::ofstream out(part);
    out << j.dump(1, ' ', false, json::error_handler_t::replace) << "\n";
    out.close();
    if (!out || std::rename(part.c_str(), to.c_str()) != 0) std::printf("veyra: a conversation could not be saved\n");
    std::erase_if(view_.history, [&](const ChatHead & h) { return h.id == view_.id; });
    view_.history.insert(view_.history.begin(), { view_.id, view_.title, j["when"].get<long long>(), (int) view_.messages.size() });
}

void Chat::send(const std::string & text, bool thinking) {
    std::string body, key;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (view_.busy || text.empty()) return;
        if (view_.id.empty()) {
            char id[32];
            const time_t now = std::time(nullptr);
            std::strftime(id, sizeof(id), "%Y%m%d-%H%M%S", std::localtime(&now));
            view_.id = id;
            for (int n = 2; access(path(view_.id).c_str(), F_OK) == 0; n++) view_.id = std::string(id) + "-" + std::to_string(n);
            view_.title = title_of(text);
        }
        view_.messages.push_back({ "user", text, "", "", 0, 0, true });
        save_locked();
        json messages = json::array();
        for (const auto & m : view_.messages) {
            if (m.role == "assistant" && m.text.empty()) continue;  // it was stopped or failed before the first word
            json one = { { "role", m.role }, { "content", m.text } };
            if (!m.thinking.empty()) one["reasoning_content"] = m.thinking;  // so that the server knows the text it already read
            messages.push_back(std::move(one));
        }
        body = json{ { "model", "veyra" }, { "stream", true }, { "stream_options", { { "include_usage", true } } }, { "messages", messages },
                     { "chat_template_kwargs", { { "enable_thinking", thinking } } } }.dump(-1, ' ', false, json::error_handler_t::replace);
        view_.messages.push_back({ "assistant", "", "", "", 0, 0, false });
        view_.busy = true, stopped_ = false, key = key_;
        version_++;
    }
    if (worker_.joinable()) worker_.join();  // it has ended: busy was false
    worker_ = std::thread([this, body = std::move(body), key = std::move(key)] { answer(body, key); });
}

void Chat::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!view_.busy) return;
    stopped_ = true;
    if (socket_ >= 0) shutdown(socket_, SHUT_RDWR);  // the server notices and ends its work
}

void Chat::answer(std::string body, std::string key) {
    std::string error;
    double first = 0, last = 0;
    int    pieces = 0, tokens = 0;
    bool   ended = false;
    Body in([&](const std::string & line) {
        if (line.compare(0, 5, "data:") != 0) return;
        const std::string data = line.substr(line.size() > 5 && line[5] == ' ' ? 6 : 5);
        if (data == "[DONE]") { ended = true; return; }
        const json j = json::parse(data, nullptr, false);
        if (!j.is_object()) return;
        if (j.contains("error")) error = j["error"].is_object() ? text_of(j["error"], "message") : "The engine reported an error.";
        if (j.contains("usage") && j["usage"].is_object() && j["usage"].contains("completion_tokens") && j["usage"]["completion_tokens"].is_number())
            tokens = j["usage"]["completion_tokens"].get<int>();
        if (!j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) return;
        const json & c = j["choices"][0];
        if (text_of(c, "finish_reason") == "length") error = "The answer reached the longest length there is room for.";
        if (!c.contains("delta") || !c["delta"].is_object()) return;
        const std::string text = text_of(c["delta"], "content"), thinking = text_of(c["delta"], "reasoning_content");
        if (text.empty() && thinking.empty()) return;
        last = seconds();
        if (!pieces++) first = last;
        std::lock_guard<std::mutex> lock(mutex_);
        view_.messages.back().text += text, view_.messages.back().thinking += thinking;
        version_++;
    });

    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in to = {};
#ifdef __FreeBSD__
    to.sin_len = sizeof(to);
#endif
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bool stopped;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        to.sin_port = htons((uint16_t) port_);
        socket_ = fd, stopped = stopped_;
    }
    bool sent = !stopped && fd >= 0 && connect(fd, (sockaddr *) &to, sizeof(to)) == 0;
    if (sent) {
        const std::string ask = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\n" +
                                (key.empty() ? std::string() : "Authorization: Bearer " + key + "\r\n") +
                                "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        for (size_t done = 0; sent && done < ask.size();) {
            const ssize_t n = ::send(fd, ask.data() + done, ask.size() - done, 0);
            if (n <= 0) sent = false;
            else done += (size_t) n;
        }
        char buf[8192];
        for (ssize_t n; !ended && (n = recv(fd, buf, sizeof(buf), 0)) > 0;) in.add(buf, (size_t) n);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (fd >= 0) close(fd);
    socket_ = -1;
    if (stopped_) error.clear();
    else if (!sent && !in.status) error = "The engine does not answer. Is a model loaded?";
    else if (in.status != 200) {
        const json j = json::parse(in.rest, nullptr, false);
        const std::string said = j.is_object() && j.contains("error") && j["error"].is_object() ? text_of(j["error"], "message") : "";
        error = !said.empty() ? said : in.status ? "The engine refused the question (" + std::to_string(in.status) + ")." : "The engine stopped while it answered.";
    } else if (!ended && error.empty()) error = "The engine stopped while it answered.";
    ChatMessage & m = view_.messages.back();
    m.done = true, m.error = error, m.tokens = tokens ? tokens : pieces;
    if (m.tokens > 1 && last > first) m.tps = (float) ((m.tokens - 1) / (last - first));
    view_.busy = false;
    save_locked();
    version_++;
}

}  // namespace veyra
