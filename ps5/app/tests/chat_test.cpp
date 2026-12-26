// The TV's chat against a small server on this computer: ps5/app/tests/run.sh
// SPDX-License-Identifier: GPL-3.0-or-later
#include "chat.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "chat_test: line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static std::string chunk(const std::string & s) {
    char n[16];
    std::snprintf(n, sizeof(n), "%zx\r\n", s.size());
    return n + s + "\r\n";
}
static std::string event(const std::string & delta) { return "data: {\"choices\":[{\"index\":0,\"delta\":{" + delta + "}}]}\n\n"; }

int main() {
    const int door = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in at = {};
    at.sin_family = AF_INET, at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(at);
    CHECK(bind(door, (sockaddr *) &at, sizeof(at)) == 0 && listen(door, 4) == 0 && getsockname(door, (sockaddr *) &at, &len) == 0);
    std::string asked;
    std::thread server([&] {
        for (int turn = 0; turn < 4; turn++) {
            const int fd = accept(door, nullptr, nullptr);
            std::string r;
            char buf[4096];
            for (size_t want = 0; want == 0 || r.size() < want;) {
                const ssize_t n = recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                r.append(buf, (size_t) n);
                const size_t end = r.find("\r\n\r\n");
                if (end != std::string::npos) want = end + 4 + (size_t) std::atol(r.c_str() + r.find("Content-Length: ") + 16);
            }
            asked = r;
            std::string out;
            if (turn == 0) {  // like veyrad: until the connection closes
                out = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n" + event("\"reasoning_content\":\"Hm.\"") + event("\"content\":\"Hel\"") +
                      event("\"content\":\"lo\\n\"") + "data: {\"choices\":[],\"usage\":{\"completion_tokens\":9}}\n\ndata: [DONE]\n\n";
            } else if (turn == 1) {  // like llama-server: in pieces, cut in the middle of a line
                const std::string all = event("\"content\":\"One two\"") + "data: [DONE]\n\n";
                out = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + chunk(all.substr(0, 11)) + chunk(all.substr(11, 30)) + chunk(all.substr(41)) + chunk("");
            } else if (turn == 2) out = "HTTP/1.1 400 Bad Request\r\nContent-Length: 46\r\n\r\n{\"error\":{\"message\":\"the prompt is too long\"}}";
            else out = "HTTP/1.1 200 OK\r\n\r\n" + event("\"content\":\"Endless\"");
            ::send(fd, out.data(), out.size(), 0);
            if (turn == 3) while (recv(fd, buf, sizeof(buf), 0) > 0) {}  // until the chat hangs up
            close(fd);
        }
    });
    const auto folder = std::filesystem::temp_directory_path() / ("veyra-chat-" + std::to_string(getpid()));
    std::filesystem::create_directories(folder);
    std::ofstream(folder / "broken.json") << "{";
    std::ofstream(folder / "20250101-000000.json") << "[1]";
    const auto wait = [](veyra::Chat & c) { while (c.view().busy) usleep(1000); };
    {
        veyra::Chat c;
        c.start(folder, ntohs(at.sin_port));
        c.set_key("secret");
        CHECK(c.view().history.empty());
        c.send("Say hello\nplease", true);
        wait(c);
        veyra::ChatView v = c.view();
        CHECK(v.messages.size() == 2 && v.messages[1].text == "Hello\n" && v.messages[1].thinking == "Hm.");
        CHECK(v.messages[1].tokens == 9 && v.messages[1].done && v.messages[1].error.empty());
        CHECK(v.title == "Say hello" && v.history.size() == 1);
        CHECK(asked.find("Authorization: Bearer secret\r\n") != std::string::npos && asked.find("\"enable_thinking\":true") != std::string::npos);
        c.send("More", false);
        wait(c);
        CHECK(c.view().messages.back().text == "One two");
        CHECK(asked.find("\"reasoning_content\":\"Hm.\"") != std::string::npos && asked.find("\"enable_thinking\":false") != std::string::npos);
        c.send("Too much", false);
        wait(c);
        CHECK(c.view().messages.back().error == "the prompt is too long");
        c.send("Again", false);
        while (c.view().messages.back().text.empty()) usleep(1000);
        c.fresh();  // not while it writes
        CHECK(c.view().messages.size() == 8);
        c.stop();
        wait(c);
        CHECK(c.view().messages.back().text == "Endless" && c.view().messages.back().error.empty());
    }
    server.join();
    veyra::Chat c;  // the next start
    c.start(folder, ntohs(at.sin_port));
    CHECK(c.view().history.size() == 1 && c.view().history[0].messages == 8 && c.view().messages.empty());
    const std::string id = c.view().history[0].id;
    c.open("../../etc/passwd");
    CHECK(c.view().messages.empty());
    c.open(id);
    CHECK(c.view().messages.size() == 8 && c.view().messages[1].text == "Hello\n" && c.view().messages[1].tokens == 9);
    close(door);
    c.send("Anyone?", false);
    wait(c);
    CHECK(c.view().messages.back().error.find("does not answer") != std::string::npos);
    c.remove(id);
    CHECK(c.view().history.empty() && c.view().messages.empty() && !std::filesystem::exists(folder / (id + ".json")));
    CHECK(std::filesystem::exists(folder / "broken.json"));
    std::filesystem::remove_all(folder);
    std::puts("chat_test: OK");
}
