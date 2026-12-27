// A made-up Hugging Face in place of fetch.cpp, for the tests of what uses it.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "fetch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fake {

inline std::mutex lock;
inline std::vector<std::string> asked;                 // every address, in order
inline std::map<std::string, std::string> pages;       // what is behind an address
inline std::atomic<uint64_t> stall_at{ UINT64_MAX };   // a stream gives nothing from this byte on
inline std::atomic<int> streams{ 0 };                  // how many were begun
inline std::atomic<uint64_t> sent{ 0 };                // bytes, without those of streams

inline bool page(const std::string & url, std::string * body) {
    std::lock_guard<std::mutex> hold(lock);
    asked.push_back(url);
    const auto it = pages.find(url);
    if (it != pages.end()) {
        *body = it->second;
    }
    return it != pages.end();
}

template <typename T> void put(std::string & to, T value) { to.append((const char *) &value, sizeof(value)); }
inline void put(std::string & to, const std::string & text) { put(to, (uint64_t) text.size()), to += text; }

// A GGUF with some layers of 256 small experts, as a Qwen4 has them, or one of another kind, and a vocabulary, if there
// are words. The word `odd` is another one.
inline std::string gguf(const std::string & arch, uint32_t layers, uint32_t experts = 256, uint32_t type = 18, uint32_t words = 0, uint32_t odd = UINT32_MAX) {
    struct Tensor { std::string name; uint32_t type; std::vector<uint64_t> dims; uint64_t bytes; };
    std::vector<Tensor> tensors = { { "token_embd.weight", 8, { 512, 96 }, 512 * 96 / 32 * 34 } };
    for (uint32_t l = 0; l < layers && experts; l++) {
        for (const char * part : { "gate", "up", "down" }) {
            tensors.push_back({ "blk." + std::to_string(l) + ".ffn_" + part + "_exps.weight", type, { 512, 16, experts }, 512 * 16 * experts / 256 * (type == 18 ? 98 : 144) });
        }
    }
    const std::pair<const char *, uint32_t> values[] = {
        { "block_count", layers }, { "attention.head_count", 16 }, { "attention.head_count_kv", 2 }, { "embedding_length", 512 },
        { "attention.key_length", 128 }, { "attention.value_length", 128 }, { "full_attention_interval", 4 }, { "context_length", 1048576 },
    };
    std::string out = "GGUF";
    put(out, (uint32_t) 3), put(out, (uint64_t) tensors.size()), put(out, (uint64_t) (1 + std::size(values) + (words ? 3 : 0)));
    put(out, std::string("general.architecture")), put(out, (uint32_t) 8), put(out, arch);
    for (const auto & [key, value] : values) {
        put(out, arch + "." + key), put(out, (uint32_t) 4), put(out, value);
    }
    if (words) {
        put(out, std::string("tokenizer.ggml.tokens")), put(out, (uint32_t) 9), put(out, (uint32_t) 8), put(out, (uint64_t) words);
        for (uint32_t i = 0; i < words; i++) {
            put(out, i == odd ? std::string("something longer than the others") : "word" + std::to_string(i));
        }
        put(out, std::string("tokenizer.ggml.token_type")), put(out, (uint32_t) 9), put(out, (uint32_t) 5), put(out, (uint64_t) words);
        out.resize(out.size() + 4 * (size_t) words, 1);
        put(out, std::string("tokenizer.ggml.bos_token_id")), put(out, (uint32_t) 4), put(out, (uint32_t) 1);
    }
    uint64_t at = 0;
    for (const auto & t : tensors) {
        put(out, t.name), put(out, (uint32_t) t.dims.size());
        for (const uint64_t d : t.dims) {
            put(out, d);
        }
        put(out, t.type), put(out, at);
        at = (at + t.bytes + 31) / 32 * 32;
    }
    out.resize((out.size() + 31) / 32 * 32);
    const size_t base = out.size();
    out.resize(base + at);
    uint64_t random = 88172645463325252ull;
    for (size_t i = base; i + 8 <= out.size(); i += 8) {
        random ^= random << 13, random ^= random >> 7, random ^= random << 17;
        std::memcpy(&out[i], &random, 8);
    }
    return out;
}

}  // namespace fake

namespace veyra {

FetchResult https_get(const std::string & url, const FetchSink & sink, uint64_t from, uint64_t length) {
    FetchResult r;
    std::string body;
    if (!fake::page(url, &body)) {
        r.status = 404, r.error = "HTTP 404";
        return r;
    }
    r.status = from || length ? 206 : 200;
    const uint64_t end = length ? std::min<uint64_t>(from + length, body.size()) : body.size();
    while (from + r.bytes < end) {
        const size_t n = std::min<uint64_t>(300000, end - from - r.bytes);
        if (!sink(body.data() + from + r.bytes, n)) {
            r.error = "stopped";
            break;
        }
        r.bytes += n, fake::sent += n;
    }
    return r;
}

struct Https::Connection {};
Https::Https(std::function<bool()> stopped) : stopped_(std::move(stopped)) {}
Https::~Https() = default;
FetchResult Https::get(const std::string & url, const FetchSink & sink, uint64_t from, uint64_t length) { return https_get(url, sink, from, length); }

bool https_stream(const std::string & url, uint64_t from, uint64_t until, const FetchSink & take, const std::function<bool(StreamStatus &)> & tick, std::string * error, uint64_t piece) {
    fake::streams += piece > (1u << 20);
    std::string body;
    StreamStatus s;
    const bool there = fake::page(url, &body);
    for (uint64_t at = from; at < until;) {
        s.waiting = !there || at >= fake::stall_at, s.error = !there ? "HTTP 404" : s.waiting ? "the connection was lost" : "";
        if (!tick(s)) {
            return false;
        }
        if (!there) {
            *error = s.error;
            return false;
        }
        if (s.waiting) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        const size_t n = std::min<uint64_t>({ 700001, piece, until - at, fake::stall_at - at });
        fake::sent += piece > (1u << 20) ? 0 : n;
        if (!take(body.data() + at, n)) {
            return false;
        }
        at += n, s.received += n;
    }
    return true;
}

}  // namespace veyra
