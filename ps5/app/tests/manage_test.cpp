// The part of the control API behind Control: settings, downloads and the market, with a made-up Hugging Face.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "control.hpp"
#include "fake_hub.hpp"
#include "manage.hpp"
#include "updates.hpp"
#include "screen/star_code.hpp"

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

static const std::string content = "GGUF, more or less";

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

// What a phone reads in the code of the star button. Its first bytes are the text; the correction behind them is not checked.
static std::string star_address() {
    using ui::kStarCode, ui::star_dot;
    std::vector<int> bits;
    bool up = true;
    for (int right = kStarCode - 1; right > 0; right -= 2, up = !up) {
        if (right == 6) right--;  // the column of the timing dots
        for (int i = 0; i < kStarCode; i++)
            for (int at : { right, right - 1 }) {
                const int row = up ? kStarCode - 1 - i : i;
                const bool corner = (row < 9 && (at < 9 || at > 20)) || (row > 20 && at < 9), mark = std::abs(row - 22) < 3 && std::abs(at - 22) < 3;
                if (!corner && !mark && row != 6) bits.push_back(star_dot(row, at) != (((row + at) % 2 + row * at % 3) % 2 == 0));
            }
    }
    size_t next = 0;
    const auto read = [&](int count) { int v = 0; while (count--) v = v * 2 + bits.at(next++); return v; };
    std::string text;
    if (read(4) == 4) for (int n = read(8); n--;) text += (char) read(8);
    return text;
}

// Whether there is a newer version: asked only if it may, once a day, and an hour after the site did not answer.
static void test_updates() {
    const auto newer = [](const std::string & v, const std::string & ours) { return !newer_version("{\"version\": \"" + v + "\"}", ours).empty(); };
    assert(newer("1.10.0", "1.9.9") && newer("2.0", "1.9.9") && !newer("1.2.0", "1.2.0") && !newer("1.1.9", "1.2.0") && !newer("nightly", "1.2.0"));
    const auto answer = [](const std::string & v) { return "{\"version\": \"" + v + "\", \"date\": \"2099-01-01\", \"files\": {}}"; };
    assert(newer_version(answer("99.1.0"), "1.2.0") == "99.1.0" && newer_version(answer("9.9 <b>"), "1.2.0").empty());
    assert(newer_version("", "1.2.0").empty() && newer_version("[]", "1.2.0").empty() && newer_version("{\"version\":5}", "1.2.0").empty());

    Updates updates;
    const auto asked = [] {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::lock_guard<std::mutex> hold(fake::lock);
        return std::count(fake::asked.begin(), fake::asked.end(), std::string(kNewest));
    };
    updates.tick(false, 100);
    assert(asked() == 0);
    updates.tick(true, 100);  // no answer
    assert(asked() == 1 && updates.newer().empty());
    updates.tick(true, 200), updates.tick(true, 3700);
    assert(asked() == 1);
    fake::pages[kNewest] = answer("99.1.0");
    updates.tick(true, 3900);
    assert(asked() == 2 && updates.newer() == "99.1.0");
    updates.tick(true, 3900 + 23 * 3600);
    assert(asked() == 2);
    updates.tick(true, 3900 + 25 * 3600);
    assert(asked() == 3);
    updates.tick(false, 3900 + 26 * 3600);  // turned off: the notice goes too
    assert(asked() == 3 && updates.newer().empty());
}

int main() {
    assert(star_address() == "https://github.com/ljcatherine/veyra");
    test_updates();
    const auto folder = std::filesystem::current_path() / "models";
    Market market;
    const std::string hub = "https://huggingface.co";
    fake::pages[hub + "/api/models/a/b-GGUF/tree/main?recursive=true"] =
        R"([{"path":"b-Q2.gguf","size":18},{"path":"mmproj-b.gguf","size":3},{"path":"big.gguf","size":99000000000},{"path":"README.md","size":2}])";
    fake::pages[hub + "/api/models?filter=gguf&sort=downloads&direction=-1&limit=30&expand%5B%5D=gguf&expand%5B%5D=downloads&search=some%20words"] = R"([{"id":"a/b-GGUF","downloads":7}])";
    fake::pages[hub + "/a/b-GGUF/resolve/main/b-Q2.gguf"] = content;
    market.start({ 11.0, "downloads.json", false, { folder.string() }, {} });
    Manage manage(market);
    // A settings file somebody has been in: what makes no sense keeps its default.
    const std::string broken = "broken-settings.json";
    std::ofstream(broken) << R"({"auto_load":"yes","default_model":7,"longest_context":-1,"kv_type":null,"scratch_limit_gib":99999999999,"sounds":false})";
    Settings expected;
    expected.sounds = false;
    assert(load_settings(broken.c_str()) == expected && save_settings(broken.c_str(), expected) && load_settings(broken.c_str()) == expected);
    // Before 1.3 nothing was kept unless someone had written so.
    std::ofstream(broken) << R"({"saved_texts_gib":0})";
    assert(load_settings(broken.c_str()) == Settings{});
    std::ofstream(broken) << R"({"saved_texts_gib":24})";
    assert(load_settings(broken.c_str()).kept_texts_gib == 24);
    std::ofstream(broken) << R"({"saved_texts_gib":24,"kept_texts_gib":0})";
    assert(load_settings(broken.c_str()).kept_texts_gib == 0);
    std::filesystem::remove(broken);

    Settings settings;
    settings.download_dir = folder.string();
    ModelRow row;
    row.file = "/data/veyra/models/some.gguf", row.own = true;
    ModelRow loaded = row, whole = row, foreign = row;
    loaded.file = "/data/veyra/models/loaded.gguf", loaded.current = true;
    whole.file = (folder / "whole.gguf").string(), whole.whole = true, whole.file_bytes = 1000;
    foreign.file = "/data/PS5LM/models/some.gguf", foreign.own = false;
    const std::string id = Control::model_id(row.file);
    manage.publish(settings, { row, loaded, whole, foreign });
    const auto ask = [&](const char * method, const std::string & what, const std::string & query = "") { return manage.handle(method, "/v1/control/" + what, query); };

    const auto f = Manage::fields("a=b%2Fc&d=e+f&g&h=%zz&=x");
    assert(f.at("a") == "b/c" && f.at("d") == "e f" && f.at("g").empty() && f.at("h") == "%zz");
    assert(Manage::fields("").empty() && Manage::fields("a=%2").at("a") == "%2");

    // Settings: a change waits for the main thread, and is all or nothing.
    assert(json::parse(ask("GET", "settings")->second)["longest_context"] == 524288);
    auto r = ask("POST", "settings", "longest_context=131072&drafts=off&kept_texts_gib=0&default_model=" + id);
    assert(r->first == 200 && json::parse(r->second)["drafts"] == false && json::parse(r->second)["default_model"] == id);
    for (const char * bad : { "longest_context=12", "longest_context=9999999", "longest_context=1e5", "kv_type=f32", "drafts=maybe", "default_model=/etc/passwd",
                              "download_dir=/data", "kv_type=q4_0&nothing=1", "scratch_limit_gib=-1", "kept_texts_gib=1025" }) {
        assert(ask("POST", "settings", bad)->first == 400);
    }
    const auto wanted = manage.take_settings();
    assert(wanted && wanted->ctx_cap == 131072 && !wanted->kept_texts_gib && !wanted->drafts && wanted->kv_type == "auto" && wanted->default_model == row.file);
    assert(wanted->download_dir == settings.download_dir && !manage.take_settings());

    // One question each.
    assert(!manage.take_quit() && ask("POST", "quit")->first == 202 && manage.take_quit() && !manage.take_quit());
    assert(!manage.take_rescan() && ask("POST", "models/rescan")->first == 202 && manage.take_rescan() && !manage.take_rescan());
    assert(!manage.take_forget() && ask("POST", "texts/delete")->first == 202 && manage.take_forget() && !manage.take_forget() && !ask("GET", "texts/delete"));
    assert(!ask("GET", "quit") && !ask("GET", "other") && !manage.handle("GET", "/settings", "") && !manage.take_quit());

    // A model is deleted if it is Veyra's to delete and not in use, and taken apart if it has to be.
    const auto model = [&](const ModelRow & r, const char * what) { return ask("POST", "models/" + Control::model_id(r.file) + "/" + what)->first; };
    assert(manage.take_delete().empty() && model(row, "delete") == 202 && manage.take_delete() == row.file && manage.take_delete().empty());
    assert(model(loaded, "delete") == 409 && model(foreign, "delete") == 409 && ask("POST", "models/0123456789abcdef/delete")->first == 404 && manage.take_delete().empty());
    assert(model(row, "pack") == 409 && !ask("GET", "models/" + id + "/delete") && model(whole, "pack") == 202);
    for (int i = 0; i < 100 && json::parse(ask("GET", "downloads")->second)["downloads"][0]["state"] != "failed"; i++) usleep(50000);
    assert(json::parse(ask("GET", "downloads")->second)["downloads"][0]["note"].get<std::string>().find("cannot open") != std::string::npos);
    assert(ask("POST", "downloads/0/remove")->first == 202);

    // The market.
    assert(json::parse(ask("GET", "market", "search=some+words")->second)["repos"][0]["repo"] == "a/b-GGUF");
    const json files = json::parse(ask("GET", "market", "repo=a/b-GGUF")->second)["files"];
    assert(files.size() == 2 && files[0]["name"] == "b-Q2.gguf" && files[0]["too_big"] == false && files[1]["too_big"] == true);
    assert(ask("GET", "market", "repo=a/nothing")->first == 503);
    const size_t before = fake::asked.size();
    for (const char * bad : { "repo=a", "repo=a/b/c", "repo=../b", "repo=/b", "repo=a%0a/b", "repo=a/b%3Fx" }) {
        assert(ask("GET", "market", bad)->first == 400 && ask("POST", "downloads", bad)->first == 400);
    }
    assert(fake::asked.size() == before);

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
