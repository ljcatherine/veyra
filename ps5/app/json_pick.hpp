// A value out of JSON that a person, an older version or a server wrote. What is missing or of another type gives the
// default: json::value() throws at a wrong type, and an exception nobody expects ends the app.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <nlohmann/json.hpp>

#include <limits>
#include <string>
#include <type_traits>

namespace veyra {

template <class T> T pick(const nlohmann::json & j, const char * key, T otherwise) {
    if (!j.is_object()) return otherwise;
    const auto it = j.find(key);
    if (it == j.end()) return otherwise;
    if constexpr (std::is_same_v<T, std::string>) {
        return it->is_string() ? it->template get<std::string>() : otherwise;
    } else if constexpr (std::is_same_v<T, bool>) {
        return it->is_boolean() ? it->template get<bool>() : otherwise;
    } else {
        static_assert(std::is_unsigned_v<T>);
        // Written as "5" it is unsigned; "-5" and "5.5" are not, and mean nothing here.
        if (!it->is_number_unsigned()) return otherwise;
        const uint64_t v = it->template get<uint64_t>();
        return v <= std::numeric_limits<T>::max() ? (T) v : otherwise;
    }
}

// The list behind a key, or an empty one.
inline nlohmann::json pick_list(const nlohmann::json & j, const char * key) {
    return j.is_object() && j.contains(key) && j[key].is_array() ? j[key] : nlohmann::json::array();
}

}  // namespace veyra
