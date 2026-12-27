// SPDX-License-Identifier: GPL-3.0-or-later
#include "fetch.hpp"

#include "random.hpp"
#include "version.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

#include <mbedtls/error.h>
#include <mbedtls/platform.h>
#include <mbedtls/platform_time.h>
#include <mbedtls/platform_util.h>
#include <mbedtls/ssl.h>
#include <mbedtls/x509_crt.h>
#include <psa/crypto.h>

#ifdef __PROSPERO__
extern "C" {
int sceNetInit(void);
int sceNetPoolCreate(const char * name, int size, int flags);
int sceNetResolverCreate(const char * name, int pool, int flags);
int sceNetResolverStartNtoa(int resolver, const char * host, in_addr_t * address, int timeout_us, int retries, int flags);
int sceNetResolverDestroy(int resolver);
}
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

// ------------------------------------------------------------- what Mbed TLS asks of the platform

extern "C" int mbedtls_platform_get_entropy(psa_driver_get_entropy_flags_t flags, size_t * bits, unsigned char * to, size_t bytes) {
    if (flags != 0 || !veyra::random_bytes(to, bytes)) {
        return PSA_ERROR_INSUFFICIENT_ENTROPY;
    }
    *bits = 8 * bytes;
    return 0;
}

extern "C" mbedtls_ms_time_t mbedtls_ms_time(void) {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// The date of a time, in UTC (Howard Hinnant's civil_from_days).
extern "C" struct tm * mbedtls_platform_gmtime_r(const mbedtls_time_t * at, struct tm * to) {
    const long long t = *at, days = (t >= 0 ? t : t - 86399) / 86400, left = t - days * 86400;
    const long long z = days + 719468, era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned  doe = (unsigned) (z - era * 146097), yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const unsigned  doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153, month = mp < 10 ? mp + 3 : mp - 9;
    *to = {};
    to->tm_mday = (int) (doy - (153 * mp + 2) / 5 + 1);
    to->tm_mon = (int) month - 1;
    to->tm_year = (int) (yoe + era * 400 + (month <= 2) - 1900);
    to->tm_hour = (int) (left / 3600), to->tm_min = (int) (left / 60 % 60), to->tm_sec = (int) (left % 60);
    return to;
}

namespace veyra {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr double kConnect = 15, kSilence = 20;  // seconds
constexpr int    kSocketBuffer = 512 << 10;     // the console allows no more, and gives 64 KiB if nobody asks
constexpr size_t kStack = 512 << 10;
constexpr const char * kNoMemory = "there is no memory for a connection";

// ------------------------------------------------------------- names

std::mutex g_names;
std::map<std::string, std::pair<in_addr, Clock::time_point>> g_known;

bool address_of(const std::string & host, in_addr * to) {
    std::lock_guard<std::mutex> lock(g_names);
    if (const auto it = g_known.find(host); it != g_known.end() && since(it->second.second) < 300) {
        *to = it->second.first;
        return true;
    }
    if (inet_pton(AF_INET, host.c_str(), to) == 1) {
        return true;
    }
#ifdef __PROSPERO__
    static const int pool = (sceNetInit(), sceNetPoolCreate("veyra-names", 16 << 10, 0));
    in_addr_t found = 0;
    const int resolver = pool < 0 ? pool : sceNetResolverCreate("veyra-names", pool, 0);
    const int rc = resolver < 0 ? resolver : sceNetResolverStartNtoa(resolver, host.c_str(), &found, 5 * 1000 * 1000, 2, 0);
    if (resolver >= 0) {
        sceNetResolverDestroy(resolver);
    }
    if (rc < 0) {
        std::printf("veyra: no address for %s: 0x%x\n", host.c_str(), rc);
        return false;
    }
    to->s_addr = found;
#else
    addrinfo hints = {}, * list = nullptr;
    hints.ai_family = AF_INET, hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &list) != 0 || !list) {
        return false;
    }
    *to = ((const sockaddr_in *) (const void *) list->ai_addr)->sin_addr;
    freeaddrinfo(list);
#endif
    g_known[host] = { *to, Clock::now() };
    return true;
}

void forget_address(const std::string & host) {
    std::lock_guard<std::mutex> lock(g_names);
    g_known.erase(host);
}

// ------------------------------------------------------------- TLS

struct Tls {
    std::mutex  mutex;
    std::string roots;
    bool        tried = false;
    std::string error;
    mbedtls_ssl_config config;
    mbedtls_x509_crt   authorities;
} g_tls;

std::string tls_error(int code) {
    char text[160];
    mbedtls_strerror(code, text, sizeof(text));
    return text;
}

// Made once for the process.
const mbedtls_ssl_config * tls_config(std::string * error) {
    std::lock_guard<std::mutex> lock(g_tls.mutex);
    if (!g_tls.tried) {
        g_tls.tried = true;
        mbedtls_ssl_config_init(&g_tls.config);
        mbedtls_x509_crt_init(&g_tls.authorities);
        std::string pem;
        if (FILE * f = std::fopen(g_tls.roots.c_str(), "rb")) {
            char some[16384];
            for (size_t n; (n = std::fread(some, 1, sizeof(some), f)) > 0;) {
                pem.append(some, n);
            }
            std::fclose(f);
        }
        if (psa_crypto_init() != PSA_SUCCESS) {
            g_tls.error = "the processor gives no random numbers for a safe connection";
        } else if (mbedtls_x509_crt_parse(&g_tls.authorities, (const unsigned char *) pem.c_str(), pem.size() + 1) < 0 || g_tls.authorities.version == 0) {
            g_tls.error = "cannot read the list of certificate authorities, " + g_tls.roots;
        } else if (const int rc = mbedtls_ssl_config_defaults(&g_tls.config, MBEDTLS_SSL_IS_CLIENT, MBEDTLS_SSL_TRANSPORT_STREAM, MBEDTLS_SSL_PRESET_DEFAULT)) {
            g_tls.error = tls_error(rc);
        } else {
            mbedtls_ssl_conf_authmode(&g_tls.config, MBEDTLS_SSL_VERIFY_REQUIRED);
            mbedtls_ssl_conf_ca_chain(&g_tls.config, &g_tls.authorities, nullptr);
        }
    }
    *error = g_tls.error;
    return g_tls.error.empty() ? &g_tls.config : nullptr;
}

// Why a certificate was refused.
std::string distrust(const std::string & host, uint32_t flags) {
    if (flags & (MBEDTLS_X509_BADCERT_FUTURE | MBEDTLS_X509_BADCERT_EXPIRED)) {
        struct tm t;
        const mbedtls_time_t now = std::time(nullptr);
        char date[48];
        mbedtls_platform_gmtime_r(&now, &t);
        std::snprintf(date, sizeof(date), "%04d-%02d-%02d", t.tm_year + 1900, t.tm_mon + 1, t.tm_mday);
        return "the certificate of " + host + " is not valid on " + date + ". If that is not today, set the console's date and time";
    }
    if (flags & MBEDTLS_X509_BADCERT_CN_MISMATCH) {
        return "another server answered for " + host + ". The network may ask for a sign-in first";
    }
    return "the certificate of " + host + " is not from an authority Veyra knows";
}

struct Url {
    std::string host, path;
    uint16_t    port = 443;
    bool        ok = false;
};
Url parse_url(const std::string & s) {
    Url u;
    if (s.rfind("https://", 0) != 0) {
        return u;
    }
    const size_t end = std::min(s.find('#'), s.size()), slash = std::min(s.find_first_of("/?", 8), end);
    u.host = s.substr(8, slash - 8);
    u.path = s.substr(slash, end - slash);
    if (u.path.empty() || u.path[0] == '?') {
        u.path = "/" + u.path;
    }
    if (const size_t colon = u.host.find(':'); colon != std::string::npos) {
        const int port = std::atoi(u.host.c_str() + colon + 1);
        if (port < 1 || port > 65535) {
            return u;
        }
        u.port = (uint16_t) port;
        u.host.resize(colon);
    }
    // Nothing that could end a line of the request.
    u.ok = !u.host.empty() && u.host.find('@') == std::string::npos &&
           std::none_of(s.begin(), s.end(), [](unsigned char c) { return c <= ' ' || c == 127; });
    return u;
}

std::string lower(std::string s) {
    for (auto & c : s) {
        c = (char) (c >= 'A' && c <= 'Z' ? c + 32 : c);
    }
    return s;
}

}  // namespace

void https_roots(const std::string & path) {
    std::lock_guard<std::mutex> lock(g_tls.mutex);
    g_tls.roots = path;
}

// ------------------------------------------------------------- a connection

struct Https::Connection {
    Https &     owner;
    std::string host;
    int         fd = -1;
    bool        refused = false;     // asking again changes nothing
    bool        finished = false;    // the server said that this was all
    std::string trouble;             // why it broke, in words
    mbedtls_ssl_context ssl;
    std::vector<unsigned char> raw = std::vector<unsigned char>(256 << 10);  // from the socket, before TLS
    size_t      raw_at = 0, raw_end = 0;
    std::vector<char> plain = std::vector<char>(64 << 10);
    size_t      at = 0, end = 0;

    Connection(Https & o, std::string h) : owner(o), host(std::move(h)) { mbedtls_ssl_init(&ssl); }
    ~Connection() {
        if (fd >= 0) {
            close(fd);
        }
        mbedtls_ssl_free(&ssl);
    }
    bool stopped() const { return owner.stopped_ && owner.stopped_(); }
    bool broken(const std::string & why) {
        if (trouble.empty()) {
            trouble = why;
        }
        return false;
    }

    static int bio_send(void * self, const unsigned char * from, size_t n) {
        Connection & c = *(Connection *) self;
        for (const auto start = Clock::now();;) {
            const ssize_t done = send(c.fd, from, n, MSG_NOSIGNAL);
            if (done >= 0) {
                return (int) done;
            }
            if (errno == EINTR || ((errno == EAGAIN || errno == EWOULDBLOCK) && since(start) < kSilence && !c.stopped())) {
                continue;
            }
            c.broken("the connection to " + c.host + " was lost");
            return MBEDTLS_ERR_SSL_INTERNAL_ERROR;
        }
    }
    static int bio_recv(void * self, unsigned char * to, size_t n) {
        Connection & c = *(Connection *) self;
        for (const auto start = Clock::now(); c.raw_at == c.raw_end;) {
            const ssize_t got = recv(c.fd, c.raw.data(), c.raw.size(), 0);
            if (got > 0) {
                c.raw_at = 0, c.raw_end = (size_t) got;
            } else if (got == 0) {
                c.broken("the connection to " + c.host + " was closed");
                return 0;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (since(start) > kSilence || c.stopped()) {
                    c.broken(c.host + " has stopped answering");
                    return MBEDTLS_ERR_SSL_TIMEOUT;
                }
            } else if (errno != EINTR) {
                c.broken("the connection to " + c.host + " was lost");
                return MBEDTLS_ERR_SSL_INTERNAL_ERROR;
            }
        }
        n = std::min(n, c.raw_end - c.raw_at);
        std::memcpy(to, c.raw.data() + c.raw_at, n);
        c.raw_at += n;
        return (int) n;
    }

    bool open(uint16_t port) {
        const mbedtls_ssl_config * config = tls_config(&trouble);
        sockaddr_in to = {};
        if (!config) {
            refused = true;
            return false;
        }
        if (!address_of(host, &to.sin_addr)) {
            return broken("cannot find " + host + ". Is the console online?");
        }
        to.sin_family = AF_INET, to.sin_port = htons(port);
#ifdef __PROSPERO__
        to.sin_len = sizeof(to);
#endif
        int one = 1, size = kSocketBuffer;
        fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            return broken(std::string("no socket: ") + std::strerror(errno));
        }
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size));  // before connect(), which tells the server
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        const int flags = fcntl(fd, F_GETFL);
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int error = ::connect(fd, (const sockaddr *) &to, sizeof(to)) == 0 ? 0 : errno;
        for (const auto start = Clock::now(); error == EINPROGRESS;) {
            pollfd p = { fd, POLLOUT, 0 };
            socklen_t n = sizeof(error);
            if (poll(&p, 1, 250) > 0) {
                getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &n);
                break;
            }
            if (since(start) > kConnect || stopped()) {
                error = ETIMEDOUT;
            }
        }
        if (error != 0) {
            forget_address(host);
            return broken("cannot reach " + host + ": " + (error == ETIMEDOUT ? "no answer" : std::strerror(error)));
        }
        fcntl(fd, F_SETFL, flags);
        const timeval half = { 0, 500000 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &half, sizeof(half));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &half, sizeof(half));
        int rc = mbedtls_ssl_setup(&ssl, config);
        if (rc == 0) {
            rc = mbedtls_ssl_set_hostname(&ssl, host.c_str());
        }
        if (rc == 0) {
            mbedtls_ssl_set_bio(&ssl, this, bio_send, bio_recv, nullptr);
            while ((rc = mbedtls_ssl_handshake(&ssl)) == MBEDTLS_ERR_SSL_WANT_READ || rc == MBEDTLS_ERR_SSL_WANT_WRITE) {
            }
        }
        if (rc == 0) {
            return true;
        }
        if (const uint32_t flagged = mbedtls_ssl_get_verify_result(&ssl); flagged != 0 && flagged != UINT32_MAX) {
            refused = true;
            return broken(distrust(host, flagged));
        }
        return broken("no safe connection to " + host + ": " + tls_error(rc));
    }

    bool write(const std::string & s) {
        for (size_t done = 0; done < s.size();) {
            const int n = mbedtls_ssl_write(&ssl, (const unsigned char *) s.data() + done, s.size() - done);
            if (n > 0) {
                done += (size_t) n;
            } else if (n != MBEDTLS_ERR_SSL_WANT_READ && n != MBEDTLS_ERR_SSL_WANT_WRITE) {
                return broken("the connection to " + host + " failed: " + tls_error(n));
            }
        }
        return true;
    }
    // More of the answer into `plain`, which is empty. False at its end.
    bool fill() {
        for (;;) {
            const int n = mbedtls_ssl_read(&ssl, (unsigned char *) plain.data(), plain.size());
            if (n > 0) {
                at = 0, end = (size_t) n;
                return true;
            }
            if (n == MBEDTLS_ERR_SSL_WANT_READ || n == MBEDTLS_ERR_SSL_WANT_WRITE || n == MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET) {
                continue;
            }
            finished = n == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY;
            return broken(finished || n == 0 || n == MBEDTLS_ERR_SSL_CONN_EOF ? "the connection to " + host + " was closed"
                                                                              : "the connection to " + host + " failed: " + tls_error(n));
        }
    }
    bool line(std::string * to, size_t most) {
        for (to->clear();;) {
            if (at == end && !fill()) {
                return false;
            }
            const char * from = plain.data() + at, * stop = (const char *) std::memchr(from, '\n', end - at);
            to->append(from, stop ? stop : plain.data() + end);
            at = stop ? (size_t) (stop - plain.data()) + 1 : end;
            if (to->size() > most) {
                return broken("the answer of " + host + " makes no sense");
            }
            if (stop) {
                if (!to->empty() && to->back() == '\r') {
                    to->pop_back();
                }
                return true;
            }
        }
    }
    // Hands over n bytes, or with UINT64_MAX all there are. 1; 0 if the sink stopped it, -1 if the connection did.
    int body(uint64_t n, const FetchSink & sink, uint64_t * count) {
        const bool all = n == UINT64_MAX;
        while (n) {
            if (at == end && !fill()) {
                return all && finished ? 1 : -1;
            }
            const size_t some = (size_t) std::min<uint64_t>(n, end - at);
            if (!sink(plain.data() + at, some)) {
                return 0;
            }
            at += some, n -= all ? 0 : some, *count += some;
        }
        return 1;
    }
    int chunks(const FetchSink & sink, uint64_t * count) {
        for (std::string size, rest;;) {
            if (!line(&size, 4096)) {
                return -1;
            }
            const uint64_t n = std::strtoull(size.c_str(), nullptr, 16);
            if (n == 0) {
                while (line(&rest, 32768)) {
                    if (rest.empty()) {
                        return 1;
                    }
                }
                return -1;
            }
            if (const int done = body(n, sink, count); done <= 0) {
                return done;
            }
            if (!line(&rest, 16) || !rest.empty()) {
                return -1;
            }
        }
    }
    // The status, or -1. The names of the headers become small letters.
    int head(std::map<std::string, std::string> * headers) {
        for (std::string s;;) {
            if (!line(&s, 4096)) {
                return -1;
            }
            const int status = s.rfind("HTTP/1.", 0) == 0 && s.size() >= 12 ? std::atoi(s.c_str() + 9) : -1;
            if (status < 100) {
                broken("the answer of " + host + " makes no sense");
                return -1;
            }
            headers->clear();
            for (size_t all = 0;; all += s.size()) {
                if (!line(&s, 32768) || all > 65536) {
                    broken("the answer of " + host + " makes no sense");
                    return -1;
                }
                if (s.empty()) {
                    break;
                }
                if (const size_t colon = s.find(':'); colon != std::string::npos) {
                    std::string value = s.substr(colon + 1);
                    value.erase(0, value.find_first_not_of(" \t"));
                    value.erase(value.find_last_not_of(" \t") + 1);
                    (*headers)[lower(s.substr(0, colon))] = value;
                }
            }
            if (status >= 200) {
                return status;  // before it there may be a 1xx
            }
        }
    }
};

// ------------------------------------------------------------- requests

Https::Https(std::function<bool()> stopped) : stopped_(std::move(stopped)) {}
Https::~Https() = default;

// One request and its answer. False if a connection kept from an earlier one turned out to be closed: then a new one may
// work. `next` is where a redirect leads.
bool Https::ask(const std::string & url, uint64_t from, uint64_t length, const FetchSink & sink, FetchResult & r, std::string & next) {
    r = {};
    const Url u = parse_url(url);
    if (!u.ok) {
        r.error = "not an address Veyra can ask: " + url.substr(0, 200);
        return true;
    }
    const std::string key = u.host + ":" + std::to_string(u.port);
    auto & c = open_[key];
    const bool kept = c != nullptr;
    const auto give_up = [&] {
        r.error = c->trouble;
        r.again = !c->refused;
        open_.erase(key);
        return true;
    };
    if (!c) {
        c = std::make_unique<Connection>(*this, u.host);
        if (!c->open(u.port)) {
            return give_up();
        }
    }
    std::string request = "GET " + u.path + " HTTP/1.1\r\nHost: " + (u.port == 443 ? u.host : key) +
                          "\r\nUser-Agent: Veyra/" VEYRA_APP_VERSION "\r\nAccept: */*\r\n";
    if (length) {
        request += "Range: bytes=" + std::to_string(from) + "-" + std::to_string(from + length - 1) + "\r\n";
    } else if (from) {
        request += "Range: bytes=" + std::to_string(from) + "-\r\n";
    }
    std::map<std::string, std::string> headers;
    const bool sent = c->write(request + "\r\n");
    if (r.status = sent ? c->head(&headers) : -1; r.status < 0) {
        give_up();
        return !kept;
    }
    const auto header = [&](const char * name) { const auto it = headers.find(name); return it == headers.end() ? std::string() : it->second; };
    const bool chunked = lower(header("transfer-encoding")).find("chunked") != std::string::npos;
    if (!chunked && !header("content-length").empty()) {
        r.length = std::strtoll(header("content-length").c_str(), nullptr, 10);
    }
    const bool part = from || length, good = r.status == (part ? 206 : 200);
    if (r.status == 301 || r.status == 302 || r.status == 303 || r.status == 307 || r.status == 308) {
        next = header("location");
        if (next.rfind("//", 0) == 0) {
            next = "https:" + next;
        } else if (!next.empty() && next[0] == '/') {
            next = "https://" + key + next;
        }
        if (next.rfind("https://", 0) != 0) {
            r.error = u.host + (next.empty() ? " points to nowhere" : " points to an address that is not safe");
            next.clear();
        }
    } else if (part && r.status == 200) {
        r.error = u.host + " does not send parts of files";
    } else if (!good) {
        const std::string why = header("x-error-message");  // Hugging Face's
        r.error = !why.empty() ? why.substr(0, 200)
                : r.status == 401 || r.status == 403 ? u.host + " does not give this to everyone (" + std::to_string(r.status) + ")"
                : r.status == 404 ? u.host + " does not have this (404)"
                : r.status == 429 ? u.host + " asks to wait: too many requests (429)"
                : u.host + " answered " + std::to_string(r.status);
        r.again = r.status == 408 || r.status == 429 || r.status >= 500;
    }
    // The body, or as much of another answer's as is needed to use the connection again.
    uint64_t passed = 0;
    const FetchSink ignore = [&](const char *, size_t) { return passed < (256u << 10); };
    const FetchSink & to = good ? sink : ignore;
    uint64_t & count = good ? r.bytes : passed;
    const int done = r.status == 204 || r.status == 304 ? 1
                   : chunked ? c->chunks(to, &count)
                   : c->body(r.length >= 0 ? (uint64_t) r.length : UINT64_MAX, to, &count);
    if (done < 0 && good) {
        return give_up();
    }
    if (done <= 0 || (r.length < 0 && !chunked) || lower(header("connection")) == "close") {
        open_.erase(key);
    }
    return true;
}

FetchResult Https::get(const std::string & url, const FetchSink & sink, uint64_t from, uint64_t length) {
    const auto start = Clock::now();
    FetchResult r;
    const auto known = moved_.find(url);
    std::string at = known == moved_.end() ? url : known->second;
    for (int hops = 0;;) {
        std::string next;
        if (!ask(at, from, length, sink, r, next)) {
            ask(at, from, length, sink, r, next);
        }
        if (!next.empty() && ++hops <= 6) {
            at = next;
        } else if (next.empty() && at != url && r.status >= 400 && r.status < 500 && !r.again && moved_.erase(url)) {
            at = url;  // an address from a redirect is good for a while only
        } else {
            r.error = next.empty() ? r.error : "too many redirects";
            break;
        }
    }
    if (r.error.empty() && at != url) {
        moved_[url] = at;
    }
    r.seconds = since(start);
    return r;
}

FetchResult https_get(const std::string & url, const FetchSink & sink, uint64_t from, uint64_t length) {
    FetchResult r;
    std::function<void()> work = [&] {
        try {
            r = Https().get(url, sink, from, length);
        } catch (const std::bad_alloc &) {
            r.error = kNoMemory, r.again = true;
        }
    };
    pthread_t      t;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, kStack);
    if (pthread_create(&t, &attr, [](void * w) -> void * { (*(std::function<void()> *) w)(); return nullptr; }, &work) == 0) {
        pthread_join(t, nullptr);
    } else {
        r.error = kNoMemory, r.again = true;
    }
    pthread_attr_destroy(&attr);
    return r;
}

// ------------------------------------------------------------- several connections

namespace {

constexpr int      kMost = 32;

struct Piece {
    uint64_t at = 0, bytes = 0;
    bool     busy = false;       // a connection works on it, and `got` and `data` are its own
    uint64_t got = 0;
    std::vector<char> data;
};

struct Stream {
    std::string url;
    uint64_t    until = 0, piece = 0;
    std::atomic<bool>     stop{ false };
    std::atomic<uint64_t> received{ 0 };
    std::mutex  mutex;                          // for all below
    std::condition_variable change;
    std::deque<std::unique_ptr<Piece>> pieces;  // in the order of the file, the first one is wanted next
    std::vector<std::vector<char>> spare;
    uint64_t    next = 0;                       // the first byte without a piece
    int         connections = 1, working = 0, failures = 0;
    std::string error;
    bool        fatal = false;
};
struct Hand { Stream * s; int id; };

// The first piece nobody works on, or a new one if there is room for it.
Piece * piece_for(Stream & s, int id) {
    if (id >= s.connections) {
        return nullptr;
    }
    for (auto & p : s.pieces) {
        if (!p->busy && p->got < p->bytes) {
            return p.get();
        }
    }
    if (s.next == s.until || s.pieces.size() >= (size_t) (s.connections * 3 + 1) / 2) {
        return nullptr;
    }
    auto p = std::make_unique<Piece>();
    p->at = s.next, p->bytes = std::min(s.piece, s.until - s.next);
    if (!s.spare.empty()) {
        p->data = std::move(s.spare.back());
        s.spare.pop_back();
    }
    p->data.resize(p->bytes);
    s.next += p->bytes;
    s.pieces.push_back(std::move(p));
    return s.pieces.back().get();
}

void stream_work(Stream & s, int id) {
    Https https([&s] { return s.stop.load(); });
    std::unique_lock<std::mutex> lock(s.mutex);
    while (!s.stop && !s.fatal) {
        Piece * p = piece_for(s, id);
        if (!p) {
            s.change.wait_for(lock, std::chrono::milliseconds(500));
            continue;
        }
        p->busy = true, ++s.working;
        lock.unlock();
        const uint64_t before = p->got;
        const FetchResult r = https.get(s.url, [&](const char * from, size_t n) {
            if (s.stop || n > p->bytes - p->got) {
                return false;
            }
            std::memcpy(p->data.data() + p->got, from, n);
            p->got += n, s.received += n;
            return true;
        }, p->at + p->got, p->bytes - p->got);
        lock.lock();
        p->busy = false, --s.working;
        s.failures = p->got > before ? 0 : s.failures;
        s.change.notify_all();
        if (p->got == p->bytes || s.stop) {
            continue;
        }
        s.error = r.error.empty() ? "the server sent another number of bytes than asked for" : r.error;
        s.fatal = s.fatal || (!r.error.empty() && !r.again);
        ++s.failures;
        const double pause = std::min(30.0, 0.5 * (1 << std::min(s.failures, 6)));
        for (const auto start = Clock::now(); since(start) < pause && !s.stop && !s.fatal;) {
            s.change.wait_for(lock, std::chrono::milliseconds(250));
        }
    }
}

void * stream_main(void * arg) {
    const std::unique_ptr<const Hand> hand((const Hand *) arg);
    Stream & s = *hand->s;
    try {
        stream_work(s, hand->id);
    } catch (const std::bad_alloc &) {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.fatal = true, s.error = kNoMemory;
        s.change.notify_all();
    }
    return nullptr;
}

}  // namespace

bool https_stream(const std::string & url, uint64_t from, uint64_t until, const FetchSink & take,
                  const std::function<bool(StreamStatus &)> & tick, std::string * error, uint64_t piece) {
    Stream s;
    s.url = url, s.until = until, s.next = from, s.piece = piece;
    std::vector<pthread_t> threads;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, kStack);
    bool ok = true;
    uint64_t at = from;
    auto last = Clock::now() - std::chrono::seconds(1);
    std::unique_lock<std::mutex> lock(s.mutex);
    while (at < until && ok && !s.fatal) {
        if (since(last) >= 0.25) {
            last = Clock::now();
            StreamStatus now{ s.received, s.failures, s.working == 0 && s.failures > 0, s.error, s.connections };
            lock.unlock();
            ok = tick(now);
            lock.lock();
            s.connections = std::clamp(now.connections, 1, kMost);
            while (ok && (int) threads.size() < s.connections) {
                pthread_t t;
                auto hand = std::make_unique<Hand>(Hand{ &s, (int) threads.size() });
                if (pthread_create(&t, &attr, stream_main, hand.get()) != 0) {
                    s.connections = (int) threads.size();  // go on with those there are
                    if (threads.empty()) {
                        s.fatal = true, s.error = kNoMemory;
                    }
                    break;
                }
                (void) hand.release();
                threads.push_back(t);
            }
            s.change.notify_all();
            continue;
        }
        if (s.pieces.empty() || s.pieces.front()->busy || s.pieces.front()->got < s.pieces.front()->bytes) {
            s.change.wait_for(lock, std::chrono::milliseconds(100));
            continue;
        }
        const std::unique_ptr<Piece> p = std::move(s.pieces.front());
        s.pieces.pop_front();
        s.change.notify_all();
        lock.unlock();
        ok = take(p->data.data(), p->bytes);
        lock.lock();
        at += p->bytes;
        s.spare.push_back(std::move(p->data));
    }
    s.stop = true;
    s.change.notify_all();
    lock.unlock();
    for (pthread_t t : threads) {
        pthread_join(t, nullptr);
    }
    pthread_attr_destroy(&attr);
    *error = s.fatal ? s.error : "";
    return ok && at == until;
}

}  // namespace veyra
