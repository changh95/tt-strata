// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// A request the server answers with 400 and this message.
struct RequestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Json {
    enum class Type {
        null,
        boolean,
        number,
        string,
        array,
        object
    };
    Type type = Type::null;
    bool boolean = false;
    double number = 0.0;
    std::string text; // A string's value or a number's JSON text.
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    // The last field named `key`, as Python's json module keeps it.
    const Json *find(std::string_view key) const {
        for (auto field = fields.rbegin(); field != fields.rend(); ++field) {
            if (field->first == key) {
                return &field->second;
            }
        }
        return nullptr;
    }
};

// Parses one JSON document; throws RequestError when `text` is not one.
Json parse_json(std::string_view text);

// The field `key` of `object`, or null when it is absent or JSON null; throws when it has another type.
const Json *field(const Json &object, std::string_view key, Json::Type type, const char *type_name);

void append_json(std::string &out, std::string_view text);

// Appends `value` as Python's json.dumps(value, ensure_ascii=False) writes it after json.loads, the form chat
// templates' tojson renders: ", " and ": " separators, a duplicate key at its first position with its last value,
// integers as written and other numbers as Python's float repr.
void append_python_json(std::string &out, const Json &value);
void append_python_json_string(std::string &out, std::string_view text);

// Python's repr of `value`, finite or not, as json.dumps writes a float.
std::string python_float(double value);
