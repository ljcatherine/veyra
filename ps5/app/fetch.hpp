// HTTPS for the app: plain sockets with large buffers, and TLS from Mbed TLS (tls/). The system's own library
// (libSceHttp2) leaves its sockets at 64 KiB, which is 3 to 10 MB/s from a server 100 ms away, whatever the line can do.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace veyra {

struct FetchResult {
    int         status = -1;     // HTTP status, or -1 when there was no answer
    int64_t     length = -1;     // Content-Length, or -1
    uint64_t    bytes  = 0;      // body bytes handed to the sink
    double      seconds = 0;
    bool        again  = false;  // it may work another time: a lost connection, a busy server
    std::string error;           // why it did not work, for the user; empty if it did
};

using FetchSink = std::function<bool(const char *, size_t)>;  // false stops the request

// The PEM file with the authorities a server's certificate may come from. Before the first request.
void https_roots(const std::string & path);

// GET requests one after the other, over connections that stay open. For one thread, which needs 256 KiB of stack.
class Https {
  public:
    // `stopped` is asked twice a second while a server is silent.
    explicit Https(std::function<bool()> stopped = {});
    ~Https();
    Https(const Https &) = delete;
    Https & operator=(const Https &) = delete;

    // `length` bytes of `url` from the byte `from` on, or all of it if both are 0. Only the body of a good answer goes to
    // the sink. Redirects are followed, and remembered for the next request.
    FetchResult get(const std::string & url, const FetchSink & sink, uint64_t from = 0, uint64_t length = 0);

  private:
    struct Connection;
    bool ask(const std::string & url, uint64_t from, uint64_t length, const FetchSink & sink, FetchResult & r, std::string & next);
    std::function<bool()> stopped_;
    std::map<std::string, std::unique_ptr<Connection>> open_;  // by host and port
    std::map<std::string, std::string> moved_;                 // where a redirect led
};

// One request with connections and a thread of its own, so the caller needs no stack.
FetchResult https_get(const std::string & url, const FetchSink & sink, uint64_t from = 0, uint64_t length = 0);

struct StreamStatus {
    uint64_t    received = 0;     // bytes that have come, also those that wait for earlier ones
    int         failures = 0;     // in a row, over all connections
    bool        waiting  = false; // nothing comes at the moment: every connection waits to try again
    std::string error;            // the last failure
    int         connections = 1;  // set this: how many to use from now on, at most 32
};

// The bytes [from, until) of a file, in order, over several connections. `take` and `tick` run on the caller's thread;
// `tick` about four times a second, and once before anything is asked for. Either stops it by returning false. What fails
// is asked for again, from where it broke off, until `tick` has seen enough. True if all of it was taken; else `error`
// says why, or is empty if it was stopped. A connection takes `piece` bytes at a time, and up to one and a half of them
// are in memory for each.
bool https_stream(const std::string & url, uint64_t from, uint64_t until, const FetchSink & take,
                  const std::function<bool(StreamStatus &)> & tick, std::string * error, uint64_t piece = 8u << 20);

}  // namespace veyra
