// The app's HTTPS client against the servers of fetch_server.py, which starts this program.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "fetch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

#undef NDEBUG
#include <cassert>

using namespace veyra;

static std::string text;
static bool keep(const char * p, size_t n) { text.append(p, n); return true; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    assert(argc == 8);
    https_roots(argv[1]);
    std::ifstream in(argv[2], std::ios::binary);
    const std::string block(std::istreambuf_iterator<char>(in), {});
    const auto site = [&](int i) { return std::string("https://localhost:") + argv[3 + i]; };
    const std::string good = site(0), curve = site(1);
    const auto is = [&](uint64_t at, const char * p, size_t n) {
        for (size_t some; n; p += some, at += some, n -= some) {
            some = std::min(n, block.size() - at % block.size());
            if (std::memcmp(p, block.data() + at % block.size(), some) != 0) return false;
        }
        return true;
    };

    // TLS 1.3 with RSA, and TLS 1.2 with ECDSA.
    for (const auto & s : { good, curve }) {
        text.clear();
        FetchResult r = https_get(s + "/agent", keep);
        if (r.status != 200) std::printf("%s\n", r.error.c_str());
        assert(r.status == 200 && r.error.empty() && r.bytes == text.size() && r.length == (int64_t) r.bytes && text.rfind("Veyra/", 0) == 0);
    }

    // One client for many requests over the same connection, with every way to say how long an answer is.
    Https https;
    const auto get = [&](const std::string & url, uint64_t from = 0, uint64_t length = 0) { text.clear(); return https.get(url, keep, from, length); };
    for (int i = 0; i < 3; i++) {
        assert(get(good + "/chunked").error.empty() && text == "one, two, three");
        assert(get(good + "/until-the-end").error.empty() && text == "all of it");
        assert(get(good + "/hang-up").error.empty() && text == "done");
        assert(get(good + "/moved").error.empty() && text.rfind("Veyra/", 0) == 0);
    }
    FetchResult r = get(good + "/file?size=3000000", 1048000, 1100000);
    assert(r.status == 206 && r.error.empty() && r.bytes == 1100000 && is(1048000, text.data(), text.size()));
    r = get(good + "/file?size=3000000", 2999990);
    assert(r.status == 206 && r.error.empty() && text.size() == 10 && is(2999990, text.data(), 10));
    r = get(good + "/file?size=3000000");
    assert(r.status == 200 && r.error.empty() && text.size() == 3000000 && is(0, text.data(), text.size()));

    // A redirect is asked for once, and again when the address it gave is too old.
    for (int i = 0; i < 5; i++) assert(get(good + "/signed").error.empty() && text == "open");
    get(good + "/count?/signed");
    assert(text == "3");

    // Answers that are none.
    r = get(good + "/refused");
    assert(r.status == 404 && r.error == "Repository not found" && !r.again && text.empty() && r.bytes == 0);
    r = get(good + "/nothing");
    assert(r.status == 404 && !r.error.empty() && !r.again);
    r = get(good + "/no-parts", 5, 5);
    assert(r.status == 200 && !r.error.empty() && !r.again && text.empty());
    r = get(good + "/short");
    assert(!r.error.empty() && r.again && r.bytes == 10);
    r = get(good + "/cut-off");
    assert(!r.error.empty() && r.again);
    r = get(good + "/round");
    assert(r.error == "too many redirects");
    r = get(good + "/unsafe");
    assert(r.error.find("not safe") != std::string::npos);
    for (const char * bad : { "http://localhost/", "https://", "https://a b/", "https://localhost/\r\nX: y", "https://me@localhost/", "https://localhost:0/", "ftp://x/", "" }) {
        r = get(bad);
        assert(r.status == -1 && !r.error.empty() && !r.again);
    }
    // The sink stops it, and the client is good for more.
    r = https.get(good + "/file?size=300000000", [](const char *, size_t) { return false; });
    assert(r.status == 200 && r.error.empty() && r.seconds < 5);
    assert(get(good + "/agent").error.empty());

    // Servers that are not who they should be.
    r = get(site(2) + "/agent");
    assert(r.status == -1 && !r.again && r.error.find("another server") != std::string::npos);
    r = get(site(3) + "/agent");
    assert(r.status == -1 && !r.again && r.error.find("authority") != std::string::npos);
    r = get("https://localhost:1/");
    assert(r.status == -1 && r.again && r.error.find("cannot reach localhost") != std::string::npos);
    r = get("https://no-such-name.invalid/");
    assert(r.status == -1 && r.again && r.error.find("cannot find no-such-name.invalid") != std::string::npos);

    // A silent server, and somebody who has waited enough.
    {
        std::atomic<bool> stop{ false };
        Https patient([&] { return stop.load(); });
        std::thread other([&] { std::this_thread::sleep_for(std::chrono::milliseconds(700)); stop = true; });
        const double start = now();
        r = patient.get(good + "/silence", keep);
        assert(r.status == -1 && !r.error.empty() && now() - start < 3);
        other.join();
    }

    // Several connections: in order, whole, with faults, and with a number of connections that changes.
    const uint64_t size = 90000001;
    const std::string file = good + "/file?size=" + std::to_string(size);
    for (int round = 0; round < 3; round++) {
        uint64_t at = round == 2 ? 12345678 : 0;
        const uint64_t from = at;
        int ticks = 0, most = 0;
        std::string why;
        const bool ok = https_stream(round ? file + "&faults=1" : file, from, size, [&](const char * p, size_t n) {
            if (!is(at, p, n)) return false;
            at += n;
            return true;
        }, [&](StreamStatus & s) {
            s.connections = round == 1 ? 1 + ticks % 9 : 8;
            most = std::max(most, s.failures);
            return ++ticks < 1000;
        }, &why);
        std::printf("fetch: stream %d: %llu bytes, %d failures in a row at most%s%s\n", round, (unsigned long long) (at - from), most, why.empty() ? "" : ", ", why.c_str());
        assert(ok && at == size && why.empty());
    }
    std::string why;
    assert(!https_stream(good + "/refused", 0, 100, keep, [](StreamStatus &) { return true; }, &why) && why == "Repository not found");
    assert(!https_stream(file, 0, size, [](const char *, size_t) { return false; }, [](StreamStatus &) { return true; }, &why) && why.empty());
    assert(!https_stream(file, 0, size, keep, [](StreamStatus &) { return false; }, &why) && why.empty());
    assert(https_stream(file, size, size, keep, [](StreamStatus &) { return true; }, &why));
    // Nobody there: it keeps trying, says so, and ends when it is told to.
    bool waiting = false;
    const double start = now();
    assert(!https_stream("https://localhost:1/x", 0, 100, keep, [&](StreamStatus & s) { waiting = waiting || (s.waiting && !s.error.empty()); return s.failures < 3; }, &why));
    assert(waiting && now() - start < 20);
    // This certificate was good for the second it was made in.
    r = get(site(4) + "/agent");
    assert(r.status == -1 && !r.again && r.error.find("date") != std::string::npos);
    std::puts("fetch: OK");
}
