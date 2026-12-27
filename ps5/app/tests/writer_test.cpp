// The program that writes big files for the app (ps5/tools/writer.c), started through a made-up ELF loader: the files are
// the same with it, without it, and when it ends in the middle. The first argument is the program, built for this computer.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#undef NDEBUG
#include "writer.hpp"

extern "C" {
#include "vy_files.h"
}

#include <atomic>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::string            folder, program;
int                    loader_port = 0;
std::atomic<pid_t>     child = 0;
std::atomic<int>       starts = 0;
std::atomic<bool>      deaf = false;  // the loader takes the program and does nothing with it

int listen_here(int * port) {
    const int s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a = {};
    a.sin_family = AF_INET, a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t n = sizeof(a);
    assert(!bind(s, (sockaddr *) &a, sizeof(a)) && !listen(s, 4) && !getsockname(s, (sockaddr *) &a, &n));
    *port = ntohs(a.sin_port);
    return s;
}

// An ELF loader: whatever arrives on the port is a program, and runs.
void loader(int s) {
    for (int fd; (fd = accept(s, nullptr, nullptr)) >= 0;) {
        const std::string path = folder + "/loaded-" + std::to_string(starts);
        const int out = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0755);
        char some[65536];
        for (ssize_t n; (n = read(fd, some, sizeof(some))) > 0;) {
            assert(write(out, some, (size_t) n) == n);
        }
        close(out), close(fd);
        starts++;
        if (deaf) {
            continue;
        }
        const pid_t pid = fork();
        if (!pid) {
            execl(path.c_str(), path.c_str(), (char *) nullptr);
            _exit(127);
        }
        child = pid;
    }
}

std::string bytes_of(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

int start() { return veyra::start_writer(program.c_str(), loader_port); }

// Writes a file in pieces of odd sizes, and ends the program before the piece `kill_at`.
void round(const std::string & path, const std::string & data, int kill_at = -1) {
    vy_file * f = vy_file_open(path.c_str(), true);
    assert(f && vy_file_size(f, data.size()));
    int i = 0;
    for (size_t at = 0; at < data.size(); i++) {
        if (i == kill_at) {
            kill(child, SIGKILL);
            waitpid(child, nullptr, 0);
        }
        const size_t n = std::min(data.size() - at, (size_t) (i % 3 == 0 ? 1 : i % 3 == 1 ? 9 << 20 : 700001));
        assert(vy_file_write(f, data.data() + at, n, at));
        at += n;
    }
    assert(vy_file_sync(f) && vy_file_close(f) && bytes_of(path) == data);
}

}  // namespace

int main(int argc, char ** argv) {
    assert(argc == 2);
    program = argv[1];
    char made[] = "/tmp/veyra-writer-XXXXXX";
    folder = mkdtemp(made);
    const int s = listen_here(&loader_port);
    std::thread(loader, s).detach();
    std::string data(40 << 20, '\0');
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = (char) (i * 2654435761u >> 24);
    }

    // Without it.
    assert(!vy_files_helped());
    round(folder + "/a", data);
    assert(starts == 0);

    // With it, and with several threads that write one file.
    vy_files_helper(start);
    round(folder + "/b", data);
    assert(starts == 1 && vy_files_helped());
    {
        vy_file * f = vy_file_open((folder + "/c").c_str(), false);
        std::vector<std::thread> threads;
        for (size_t t = 0; t < 4; t++) {
            threads.emplace_back([&, t] {
                for (size_t at = t << 16; at < data.size(); at += 4 << 16) {
                    assert(vy_file_write(f, data.data() + at, 1 << 16, at));
                }
            });
        }
        for (auto & t : threads) {
            t.join();
        }
        assert(vy_file_close(f) && bytes_of(folder + "/c") == data);
    }

    // A place it must not write to: then the app does it itself, or fails for its own reason.
    {
        const std::string other = std::filesystem::current_path().string() + "/other";
        vy_file * f = vy_file_open(other.c_str(), true);
        assert(f && vy_file_write(f, "abc", 3, 0) && vy_file_close(f) && bytes_of(other) == "abc" && vy_files_helped());
        unlink(other.c_str());
        assert(!vy_file_open((folder + "/no/such/folder").c_str(), true) && errno == ENOENT);
    }

    // It ends in the middle: nothing is lost, and it is not started again at once.
    round(folder + "/d", data, 5);
    assert(!vy_files_helped() && starts == 1);
    round(folder + "/e", data);
    assert(starts == 1);

    // It never answers.
    deaf = true;
    vy_files_helper(start);
    round(folder + "/f", data);
    assert(starts == 2 && !vy_files_helped());

    // No loader at all, and a file that is not the program.
    vy_files_helper([] { return veyra::start_writer(program.c_str(), 1); });
    round(folder + "/g", data);
    vy_files_helper([] { return veyra::start_writer("/etc/hostname", loader_port); });
    round(folder + "/h", data);
    assert(starts == 2 && !vy_files_helped());

    std::filesystem::remove_all(folder);
    std::printf("writer: OK\n");
    return 0;
}
