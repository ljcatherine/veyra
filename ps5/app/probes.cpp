// SPDX-License-Identifier: GPL-3.0-or-later
#include "probes.hpp"

#include "fetch.hpp"

extern "C" {
#include "vy_files.h"
}

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <numeric>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
struct SceKernelAioResult { int64_t value; uint32_t state; };
struct SceKernelAioRWRequest { int64_t offset; size_t bytes; void * buffer; SceKernelAioResult * result; int fd; };
int sceKernelAioSubmitWriteCommandsMultiple(SceKernelAioRWRequest *, int, int, int32_t *);
int sceKernelAioWaitRequests(int32_t *, int, int32_t *, uint32_t, uint32_t *);
int sceKernelAioDeleteRequests(int32_t *, int, int32_t *);
}

namespace veyra {
namespace {

// One write that the system's own threads do. Returns the bytes.
ssize_t write_aio(int fd, void * from, size_t bytes, off_t at) {
    SceKernelAioResult    result = {};
    SceKernelAioRWRequest request = { at, bytes, from, &result, fd };
    int32_t id = 0, state = 0, gone = 0;
    if (sceKernelAioSubmitWriteCommandsMultiple(&request, 1, 3, &id) || sceKernelAioWaitRequests(&id, 1, &state, 1, nullptr) || sceKernelAioDeleteRequests(&id, 1, &gone)) {
        errno = EIO;
        return -1;
    }
    return result.value;
}

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr uint64_t kPiece = 512u << 20;

}  // namespace

void probe_fetch(std::string url, const std::string & folder) {
    int connections = 0, seconds = 0, at = 0;
    if (std::sscanf(url.c_str(), "%d %d %n", &connections, &seconds, &at) == 2 && at > 0) {
        url.erase(0, (size_t) at);
        const auto t0 = Clock::now();
        uint64_t taken = 0, before = 0;
        double   shown = 0;
        std::string error;
        https_stream(url, 0, UINT64_MAX, [&](const char *, size_t n) { taken += n; return true; }, [&](StreamStatus & s) {
            s.connections = connections;
            if (const double t = since(t0); t - shown >= 5) {
                std::printf("veyra: fetch %.0f s: %.2f MB/s%s%s\n", t, (s.received - before) / 1e6 / (t - shown), s.failures ? ", " : "", s.failures ? s.error.c_str() : "");
                before = s.received, shown = t;
            }
            return since(t0) < seconds;
        }, &error);
        std::printf("veyra: fetch: %llu bytes in %.1f s over %d connections, %.2f MB/s%s%s\n", (unsigned long long) taken, since(t0), connections,
                    taken / 1e6 / since(t0), error.empty() ? "" : ", ", error.c_str());
        return;
    }
    FILE * out = std::fopen((folder + "/fetch.out").c_str(), "wb");
    const FetchResult r = https_get(url, [&](const char * p, size_t n) { return out && std::fwrite(p, 1, n, out) == n; });
    if (out) {
        std::fclose(out);
    }
    std::printf("veyra: fetch %s: status %d, length %lld, %llu bytes in %.1f s (%.2f MB/s)%s%s\n", url.c_str(),
                r.status, (long long) r.length, (unsigned long long) r.bytes, r.seconds,
                r.seconds > 0 ? r.bytes / 1e6 / r.seconds : 0.0, r.error.empty() ? "" : ", ", r.error.c_str());
}

void probe_log(const std::string & what, const std::string & folder) {
    double each = 0;
    int    seconds = 0, bytes = 0, at = 0, n = 0;
    const std::string name = folder + "/log-probe";
    const int fd = open(name.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    std::vector<char> line(65536, '.');
    line[0] = '\n';
    off_t end = 0;
    for (uint64_t all = 0; std::sscanf(what.c_str() + at, "%lf %d %d %n", &each, &seconds, &bytes, &n) == 3 && each > 0 && bytes && std::abs(bytes) <= 65536; at += n) {
        const size_t one = (size_t) std::abs(bytes);
        std::string  means, longests;
        const auto t0 = Clock::now();
        fcntl(fd, F_SETFL, seconds < 0 ? O_APPEND : 0);
        while (since(t0) < std::abs(seconds)) {
            double sum = 0, longest = 0;
            int    count = 0;
            for (const auto t = Clock::now(); since(t) < std::abs(seconds) / 12.0;) {
                const auto w = Clock::now();
                const off_t place = bytes > 0 ? 0 : all % 2 << 20;  // in turns at two places, a MiB apart
                if (pwrite(fd, line.data(), one, place + (off_t) (end += one)) != (ssize_t) one) {
                    std::printf("veyra: bench-log: %s\n", strerror(errno));
                }
                const double s = since(w);
                sum += s, longest = std::max(longest, s), count++, all++;
                if (s < 1 / each) {
                    std::this_thread::sleep_for(std::chrono::duration<double>(1 / each - s));
                }
            }
            char text[32];
            std::snprintf(text, sizeof(text), " %.2f", sum / count * 1000), means += text;
            std::snprintf(text, sizeof(text), " %.0f", longest * 1000), longests += text;
        }
        std::printf("veyra: bench-log %g a second, %d bytes, %d s, %llu writes so far. ms a write:%s; longest:%s\n", each, bytes, seconds, (unsigned long long) all, means.c_str(), longests.c_str());
    }
    close(fd);
    unlink(name.c_str());
    std::printf("veyra: bench-log done\n");
}

void probe_write(std::string what, const std::string & folder) {
    char mode[8] = "", source[512] = "";
    int  mib = 0, chunk_kib = 0, sync_mib = 0, threads = 1;
    if (std::sscanf(what.c_str(), "%7s %d %d %d %d %511s", mode, &mib, &chunk_kib, &sync_mib, &threads, source) < 3 || mib < 1 || mib > 16384 || chunk_kib < 4 ||
        chunk_kib > 65536 || sync_mib < 0 || threads < 1 || threads > 16) {
        std::printf("veyra: bench-write: MODE MIB CHUNK_KIB [SYNC_MIB [THREADS [READ]]]\n");
        return;
    }
    const auto has = [&](char c) { return std::strchr(mode, c) != nullptr; };
    const uint64_t total = (uint64_t) mib << 20, chunk = (uint64_t) chunk_kib << 10, chunks = total / chunk, in_piece = kPiece / chunk;
    const std::string dir = folder + "/write-probe";
    const auto name = [&](uint64_t piece) { return dir + "/" + std::to_string(has('f') ? 0 : piece); };
    const uint64_t pieces = (chunks + in_piece - 1) / in_piece;
    mkdir(dir.c_str(), 0777);

    std::vector<uint32_t> order(chunks);
    std::iota(order.begin(), order.end(), 0u);
    if (has('r')) {
        std::shuffle(order.begin(), order.end(), std::mt19937(7));
    }
    std::vector<int> fd(pieces, -1);
    std::vector<vy_file *> file(pieces, nullptr);
    std::atomic<int> error = 0;
    for (uint64_t i = 0; i < pieces; i++) {
        fd[i] = open(name(i).c_str(), O_RDWR | O_CREAT | (has('d') ? O_DIRECT : 0), 0666);
        if (fd[i] < 0 || (has('s') && ftruncate(fd[i], (off_t) kPiece))) {
            error = errno;
        }
        if (has('w') && !(file[i] = vy_file_open(name(i).c_str(), false))) {
            error = errno;
        }
    }

    std::atomic<bool> over = false;
    std::atomic<double> worst = 0;
    std::atomic<int>  slow = 0;
    std::thread small([&] {
        while (!over) {
            const auto t = Clock::now();
            if (FILE * f = std::fopen((dir + "/small").c_str(), "wb")) {
                std::fputs("-", f), std::fclose(f);
            }
            unlink((dir + "/small").c_str());
            const double s = since(t);
            worst = std::max(worst.load(), s), slow += s > 0.1;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    const auto t0 = Clock::now();
    std::atomic<uint64_t> next = 0, done = 0;
    std::atomic<double>   longest = 0, in_sync = 0;
    const int from = source[0] ? open(source, O_RDONLY) : -1;
    const auto work = [&] {
        const std::unique_ptr<char, void (*)(void *)> buffer((char *) aligned_alloc(16384, chunk), std::free);
        std::mt19937_64 random(11);
        for (uint64_t i = 0; buffer && i + 8 <= chunk; i += 8) {
            const uint64_t v = random();
            std::memcpy(buffer.get() + i, &v, 8);
        }
        for (uint64_t i; buffer && !error && (i = next++) < chunks;) {
            if (from >= 0 && pread(from, buffer.get(), chunk, (off_t) (i * chunk)) < 0) {
                error = errno;
            }
            const auto t = Clock::now();
            const uint64_t to = order[i];
            errno = 0;
            const off_t place = (off_t) (to % in_piece * chunk);
            if ((has('w') ? (vy_file_write(file[to / in_piece], buffer.get(), chunk, (uint64_t) place) ? (ssize_t) chunk : -1) : has('a') ? write_aio(fd[to / in_piece], buffer.get(), chunk, place) : pwrite(fd[to / in_piece], buffer.get(), chunk, place)) != (ssize_t) chunk) {
                error = errno ? errno : ENOSPC;
            }
            longest = std::max(longest.load(), since(t));
            const uint64_t now = done += chunk;
            if (sync_mib && now / ((uint64_t) sync_mib << 20) != (now - chunk) / ((uint64_t) sync_mib << 20)) {
                const auto s = Clock::now();
                for (uint64_t k = 0; k < pieces; k++) {
                    file[k] ? (void) vy_file_sync(file[k]) : (void) fsync(fd[k]);
                }
                in_sync = in_sync.load() + since(s);
            }
        }
    };
    std::vector<std::thread> workers;
    for (int i = 0; i < threads; i++) {
        workers.emplace_back(work);
    }
    uint64_t before = 0;
    double   shown = 0;
    std::string line;
    while (done < chunks * chunk && !error) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (const double t = since(t0); t - shown >= 2) {
            const uint64_t now = done;
            char text[32];
            std::snprintf(text, sizeof(text), " %.0f", (now - before) / 1e6 / (t - shown));
            line += text, before = now, shown = t;
            if (t > 60) {
                error = ETIMEDOUT;
            }
        }
    }
    for (auto & w : workers) {
        w.join();
    }
    const double written = since(t0);
    for (uint64_t k = 0; k < pieces; k++) {
        file[k] ? (void) (vy_file_sync(file[k]), vy_file_close(file[k])) : (void) fsync(fd[k]);
        close(fd[k]);
    }
    const double all = since(t0);
    over = true;
    small.join();
    if (from >= 0) {
        close(from);
    }
    std::printf("veyra: bench-write %s: %s, %.1f MB/s, %.1f with the last fsync. Longest write %.0f ms, %.1f s in fsync. A small file took up to %.0f ms, %d times over 100 ms\n",
                what.c_str(), error ? strerror(error) : "ok", done / 1e6 / written, done / 1e6 / all, longest * 1000, in_sync.load(), worst * 1000, slow.load());
    std::printf("veyra: bench-write every 2 s:%s\n", line.c_str());
    if (!has('f')) {
        for (uint64_t i = 0; i < pieces; i++) {
            unlink(name(i).c_str());
        }
    }
    rmdir(dir.c_str());
    std::printf("veyra: bench-write done\n");
}

}  // namespace veyra
