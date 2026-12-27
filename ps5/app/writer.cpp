// SPDX-License-Identifier: GPL-3.0-or-later
#include "writer.hpp"

#include "random.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace veyra {
namespace {

constexpr char kMark[] = "VEYRA-WRITER:";  // then the port in the order of the network, and the secret
constexpr size_t kMarkBytes = sizeof(kMark) - 1, kSecret = 16;

sockaddr_in here(int port) {
    sockaddr_in a = {};
#ifdef __FreeBSD__
    a.sin_len = sizeof(a);
#endif
    a.sin_family      = AF_INET;
    a.sin_port        = htons((uint16_t) port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
}

bool came(int fd, int ms) {
    pollfd p = { fd, POLLIN, 0 };
    return poll(&p, 1, ms) == 1;
}

// The connection of whoever says the secret within three seconds.
int answer(int listener, const unsigned char * secret) {
    for (int tries = 0; tries < 8 && came(listener, 3000); tries++) {
        const int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) {
            continue;
        }
        unsigned char said[kSecret];
        size_t have = 0;
        while (have < kSecret && came(fd, 1000)) {
            const ssize_t n = recv(fd, said + have, kSecret - have, 0);
            if (n <= 0) {
                break;
            }
            have += (size_t) n;
        }
        if (have == kSecret && std::memcmp(said, secret, kSecret) == 0) {
            return fd;
        }
        close(fd);
    }
    return -1;
}

}  // namespace

bool send_elf(const std::string & elf, int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    const sockaddr_in to = here(port);
    bool ok = fd >= 0 && !elf.empty() && connect(fd, (const sockaddr *) &to, sizeof(to)) == 0;
    for (size_t at = 0; ok && at < elf.size();) {
        const ssize_t n = send(fd, elf.data() + at, elf.size() - at, MSG_NOSIGNAL);
        ok = n > 0, at += ok ? (size_t) n : 0;
    }
    if (fd >= 0) {
        close(fd);
    }
    return ok;
}

int start_writer() {
    return start_writer("/app0/payloads/veyra-writer.elf", 9021);
}

int start_writer(const char * path, int loader) {
    std::ifstream in(path, std::ios::binary);
    std::string elf((std::istreambuf_iterator<char>(in)), {});
    const size_t mark = elf.find(kMark);
    if (mark == std::string::npos || mark + kMarkBytes + 2 + kSecret > elf.size()) {
        std::printf("veyra: this build has no program for writing big files, so the console holds them back\n");
        return -1;
    }
    unsigned char secret[kSecret];
    sockaddr_in at = here(0);
    socklen_t length = sizeof(at);
    int fd = -1;
    const int listener = socket(AF_INET, SOCK_STREAM, 0);
    bool sent = false;
    if (listener >= 0 && random_bytes(secret, kSecret) && bind(listener, (const sockaddr *) &at, sizeof(at)) == 0 && listen(listener, 4) == 0 &&
        getsockname(listener, (sockaddr *) &at, &length) == 0) {
        std::memcpy(elf.data() + mark + kMarkBytes, &at.sin_port, 2);
        std::memcpy(elf.data() + mark + kMarkBytes + 2, secret, kSecret);
        sent = send_elf(elf, loader);
        fd   = sent ? answer(listener, secret) : -1;
    }
    if (listener >= 0) {
        close(listener);
    }
    if (fd >= 0) {
        // Requests are small and answers are waited for. A helper that hangs counts as gone.
        const int on = 1, room = 4 << 20;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &room, sizeof(room));
        const timeval wait = { 120, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof(wait));
    }
    std::printf("veyra: the program that writes big files %s\n", fd >= 0 ? "runs" : sent ? "did not answer, so the console holds them back"
                                                                                         : "could not be started, so the console holds them back: no ELF loader answers");
    return fd;
}

}  // namespace veyra
