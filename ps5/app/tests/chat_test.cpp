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
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "chat_test: line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static std::string chunk(const std::string & s) {
    char n[16];
    std::snprintf(n, sizeof(n), "%zx\r\n", s.size());
    return n + s + "\r\n";
}
static std::string event(const std::string & delta) { return "data: {\"choices\":[{\"index\":0,\"delta\":{" + delta + "}}]}\n\n"; }

// A conversation that fills the context: a server that counts, and what it is asked.
static void compaction() {
    const int door = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in at = {};
    at.sin_family = AF_INET, at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(at);
    CHECK(bind(door, (sockaddr *) &at, sizeof(at)) == 0 && listen(door, 4) == 0 && getsockname(door, (sockaddr *) &at, &len) == 0);
    std::vector<std::string> asked;
    // Used after each answer, "" as a summary fails: 79 %, 80 % and a summary, then a summary that fails and one that works.
    const struct { int prompt, tokens; const char * text; } turns[] = { { 780, 10, "First answer" }, { 790, 10, "Second answer" }, { 0, 40, "THE SUMMARY" },
        { 100, 10, "Third answer" }, { 850, 10, "Fourth answer" }, { 0, 0, "" }, { 0, 40, "SUMMARY TWO" }, { 720, 10, "Fifth answer" }, { 0, 30, "SMALL" }, { 50, 5, "Sixth answer" } };
    std::thread server([&] {
        for (const auto & turn : turns) {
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
            asked.push_back(r.substr(r.find("\r\n\r\n") + 4));
            const std::string out = !*turn.text ? "HTTP/1.1 500 No\r\n\r\n" : "HTTP/1.1 200 OK\r\n\r\n" + event("\"content\":\"" + std::string(turn.text) + "\"") +
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(turn.prompt) + ",\"completion_tokens\":" + std::to_string(turn.tokens) + "}}\n\ndata: [DONE]\n\n";
            ::send(fd, out.data(), out.size(), 0);
            close(fd);
        }
    });
    const auto has = [&](size_t i, const char * s) { return asked.at(i).find(s) != std::string::npos; };
    const auto folder = std::filesystem::temp_directory_path() / ("veyra-compact-" + std::to_string(getpid()));
    const auto say = [](veyra::Chat & c, const std::string & s) { c.send(s, false); while (c.view().busy) usleep(1000); };
    std::string id;
    {
        veyra::Chat c;
        c.start(folder, ntohs(at.sin_port)), c.set_context(1000);
        say(c, "Question one");
        CHECK(asked.size() == 1 && c.view().summed_up == 0);  // 790 of 1000: not yet
        say(c, "Q2");                                          // 800: summed up behind the answer
        CHECK(asked.size() == 3 && has(2, "Question one") && has(2, "Sum up our conversation") && has(2, "max_tokens") && !has(1, "max_tokens"));
        CHECK(!has(2, "Second answer") && c.view().summed_up == 2 && !c.view().compacting);  // the last question and answer stay as they are
        say(c, "Q3");
        CHECK(asked.size() == 4 && has(3, "THE SUMMARY") && has(3, "Q2") && has(3, "Second answer") && has(3, "Q3") && !has(3, "Question one") && !has(3, "First answer"));
        CHECK(c.view().messages.size() == 6 && c.view().messages[0].text == "Question one");  // the screen keeps every word
        say(c, "Q4");  // full again, but the summary fails
        CHECK(asked.size() == 6 && has(5, "THE SUMMARY") && c.view().summed_up == 2 && c.view().messages.back().text == "Fourth answer" && c.view().messages.back().error.empty());
        id = c.view().id;
    }
    veyra::Chat c;  // after a new start: the summary is kept, and what is full is summed up before the question
    c.start(folder, ntohs(at.sin_port)), c.set_context(1000), c.open(id);
    CHECK(c.view().summed_up == 2 && c.view().messages.size() == 8);
    say(c, "Q5");
    CHECK(asked.size() == 8 && has(6, "THE SUMMARY") && !has(6, "Q5") && has(7, "SUMMARY TWO") && has(7, "Q5") && !has(7, "THE SUMMARY") && c.view().summed_up == 6);
    c.set_context(900);  // a smaller model: too little room to sum up everything, so without an old answer, but with the question
    say(c, "Q6");
    CHECK(asked.size() == 10 && has(8, "Q4") && !has(8, "Fourth answer") && has(8, "left out of this copy") && has(9, "SMALL") && has(9, "Q6") && c.view().messages.back().text == "Sixth answer");
    c.fresh();
    CHECK(c.view().summed_up == 0);
    server.join();
    close(door);
    std::filesystem::remove_all(folder);
}

int main() {
    compaction();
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
