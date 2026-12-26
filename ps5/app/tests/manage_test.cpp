// The part of the control API behind Control: settings, downloads and the market, with a made-up Hugging Face.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "control.hpp"
#include "fetch.hpp"
#include "manage.hpp"

#include <nlohmann/json.hpp>

#undef NDEBUG
#include <arpa/inet.h>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace veyra;
using nlohmann::json;

static std::vector<std::string> asked;
static std::mutex asking;
static const std::string content = "GGUF, more or less";

namespace veyra {
FetchResult https_get(const std::string & url, const std::string &, const std::function<bool(const char *, size_t)> & sink, int, size_t) {
    { std::lock_guard<std::mutex> lock(asking); asked.push_back(url); }
    FetchResult r;
    std::string body;
    r.status = 200;
    if (url == "https://huggingface.co/api/models/a/b-GGUF/tree/main") {
        body = R"([{"path":"b-Q2.gguf","size":18},{"path":"mmproj-b.gguf","size":3},{"path":"big.gguf","size":99000000000},{"path":"README.md","size":2}])";
    } else if (url.find("/api/models?") != std::string::npos) {
        body = R"([{"id":"a/b-GGUF","downloads":7}])";
    } else if (url == "https://huggingface.co/a/b-GGUF/resolve/main/b-Q2.gguf") {
        r.status = 206, body = content;
    } else {
        r.status = 404;
    }
    sink(body.data(), body.size());
    return r;
}
int https_template() { return 0; }
}  // namespace veyra

static std::string over_http(unsigned short port, const std::string & line) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in to = {};
    to.sin_family = AF_INET, to.sin_port = htons(port), to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(connect(fd, (sockaddr *) &to, sizeof(to)) == 0);
    const std::string ask = line + " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer abcd-efgh-2345-6789-wxyz\r\n\r\n";
    assert(send(fd, ask.data(), ask.size(), 0) == (ssize_t) ask.size());
    std::string all;
    char buffer[2048];
    for (ssize_t n; (n = recv(fd, buffer, sizeof(buffer), 0)) > 0;) all.append(buffer, (size_t) n);
    close(fd);
    return all;
}

int main() {
    const auto folder = std::filesystem::current_path() / "models";
    Market market;
    market.start(11.0, "downloads.json");
    Manage manage(market);
    Settings settings;
    settings.download_dir = folder.string();
    ModelRow row;
    row.file = "/data/veyra/models/some.gguf";
    const std::string id = Control::model_id(row.file);
    manage.publish(settings, { row }, {});
    const auto ask = [&](const char * method, const std::string & what, const std::string & query = "") { return manage.handle(method, "/v1/control/" + what, query); };

    const auto f = Manage::fields("a=b%2Fc&d=e+f&g&h=%zz&=x");
    assert(f.at("a") == "b/c" && f.at("d") == "e f" && f.at("g").empty() && f.at("h") == "%zz");
    assert(Manage::fields("").empty() && Manage::fields("a=%2").at("a") == "%2");

    // Settings: a change waits for the main thread, and is all or nothing.
    assert(json::parse(ask("GET", "settings")->second)["longest_context"] == 524288);
    auto r = ask("POST", "settings", "longest_context=131072&drafts=off&default_model=" + id);
    assert(r->first == 200 && json::parse(r->second)["drafts"] == false && json::parse(r->second)["default_model"] == id);
    for (const char * bad : { "longest_context=12", "longest_context=9999999", "longest_context=1e5", "kv_type=f32", "drafts=maybe", "default_model=/etc/passwd",
                              "download_dir=/data", "kv_type=q4_0&nothing=1", "scratch_limit_gib=-1" }) {
        assert(ask("POST", "settings", bad)->first == 400);
    }
    const auto wanted = manage.take_settings();
    assert(wanted && wanted->ctx_cap == 131072 && !wanted->drafts && wanted->kv_type == "auto" && wanted->default_model == row.file);
    assert(wanted->download_dir == settings.download_dir && !manage.take_settings());

    // One question each.
    assert(!manage.take_quit() && ask("POST", "quit")->first == 202 && manage.take_quit() && !manage.take_quit());
    assert(!manage.take_rescan() && ask("POST", "models/rescan")->first == 202 && manage.take_rescan() && !manage.take_rescan());
    assert(!ask("GET", "quit") && !ask("GET", "other") && !manage.handle("GET", "/settings", "") && !manage.take_quit());

    // The market.
    assert(json::parse(ask("GET", "market", "search=some+words")->second)["repos"][0]["repo"] == "a/b-GGUF");
    const json files = json::parse(ask("GET", "market", "repo=a/b-GGUF")->second)["files"];
    assert(files.size() == 2 && files[0]["name"] == "b-Q2.gguf" && files[0]["too_big"] == false && files[1]["too_big"] == true);
    assert(ask("GET", "market", "repo=a/nothing")->first == 503);
    const size_t before = asked.size();
    for (const char * bad : { "repo=a", "repo=a/b/c", "repo=../b", "repo=/b", "repo=a%0a/b", "repo=a/b%3Fx" }) {
        assert(ask("GET", "market", bad)->first == 400 && ask("POST", "downloads", bad)->first == 400);
    }
    assert(asked.size() == before);

    // Downloads: only what the repository lists, to the folder of the settings.
    assert(ask("POST", "downloads", "repo=a/b-GGUF&file=../../x.gguf")->first == 404);
    assert(ask("POST", "downloads", "repo=a/b-GGUF&file=README.md")->first == 404);
    assert(json::parse(ask("GET", "downloads")->second)["downloads"].empty());
    assert(ask("POST", "downloads", "repo=a/b-GGUF&file=b-Q2.gguf")->first == 202);
    json d;
    for (int i = 0; i < 100 && (d.empty() || d["state"] != "done"); i++) {
        usleep(100000);
        d = json::parse(ask("GET", "downloads")->second)["downloads"][0];
    }
    assert(d["state"] == "done" && d["done"] == content.size() && d["number"] == 0);
    std::ifstream in(folder / "b-Q2.gguf");
    assert(std::string(std::istreambuf_iterator<char>(in), {}) == content);
    assert(ask("POST", "downloads/1/remove")->first == 404 && !ask("POST", "downloads/0/open") && !ask("POST", "downloads/x/pause"));
    assert(ask("POST", "downloads/0/remove")->first == 202 && json::parse(ask("GET", "downloads")->second)["downloads"].empty());

    // Through Control, with its token.
    Control control;
    control.set_more([&](const std::string & m, const std::string & p, const std::string & q) { return manage.handle(m, p, q); });
    assert(control.start_with_key("abcd-efgh-2345-6789-wxyz", false, 0));
    assert(over_http(control.port(), "GET /v1/control/settings").find("\"kv_type\":\"auto\"") != std::string::npos);
    assert(over_http(control.port(), "POST /v1/control/settings?kv_type=q4_0").find("200 OK") != std::string::npos);
    assert(manage.take_settings()->kv_type == "q4_0");
    assert(over_http(control.port(), "GET /v1/control/nothing").find("404 Not Found") != std::string::npos);
    control.stop();
    puts("manage: OK");
}
