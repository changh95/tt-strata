// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "json.h"

#include "unicode.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

struct JsonParser {
    std::string_view text;
    size_t at = 0;

    [[noreturn]] void fail(const char *what) const {
        throw RequestError("invalid JSON at byte " + std::to_string(at) + ": " + what);
    }

    void skip_space() {
        while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r')) {
            ++at;
        }
    }

    bool consume(std::string_view word) {
        if (text.substr(at, word.size()) != word) {
            return false;
        }
        at += word.size();
        return true;
    }

    uint32_t hex4() {
        if (at + 4 > text.size()) {
            fail("short \\u escape");
        }
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = char(text[at++] | 32);
            const bool digit = c >= '0' && c <= '9';
            if (!digit && (c < 'a' || c > 'f')) {
                fail("bad \\u escape");
            }
            value = value << 4 | uint32_t(digit ? c - '0' : c - 'a' + 10);
        }
        return value;
    }

    std::string string() {
        constexpr std::string_view escapes = "\"\\/bfnrt", escaped = "\"\\/\b\f\n\r\t";
        ++at;
        std::string out;
        for (;;) {
            if (at >= text.size()) {
                fail("unterminated string");
            }
            const char c = text[at++];
            if (c == '"') {
                return out;
            }
            if (uint8_t(c) < 0x20) {
                fail("control character in string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            const size_t escape = at < text.size() ? escapes.find(text[at++]) : std::string_view::npos;
            if (escape != std::string_view::npos) {
                out.push_back(escaped[escape]);
                continue;
            }
            if (text[at - 1] != 'u') {
                fail("bad escape");
            }
            uint32_t code = hex4();
            if (code >= 0xdc00 && code < 0xe000) {
                fail("unpaired surrogate");
            }
            if (code >= 0xd800 && code < 0xdc00) {
                const uint32_t low = consume("\\u") ? hex4() : 0;
                if (low < 0xdc00 || low >= 0xe000) {
                    fail("unpaired surrogate");
                }
                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
            }
            append_utf8(out, code);
        }
    }

    bool digits() {
        const size_t begin = at;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
            ++at;
        }
        return at > begin;
    }

    // The RFC 8259 number at `at`, as its text.
    std::string_view number() {
        const size_t begin = at;
        consume("-");
        if (!consume("0") && !digits()) {
            fail("unexpected character");
        }
        if (consume(".") && !digits()) {
            fail("bad number");
        }
        if (consume("e") || consume("E")) {
            if (!consume("+")) {
                consume("-");
            }
            if (!digits()) {
                fail("bad number");
            }
        }
        return text.substr(begin, at - begin);
    }

    Json value(int depth) {
        if (depth > 64) {
            fail("nesting too deep");
        }
        skip_space();
        if (at >= text.size()) {
            fail("unexpected end");
        }
        Json json;
        if (text[at] == '{') {
            json.type = Json::Type::object;
            ++at;
            skip_space();
            if (consume("}")) {
                return json;
            }
            do {
                skip_space();
                if (at >= text.size() || text[at] != '"') {
                    fail("expected a key");
                }
                std::string key = string();
                skip_space();
                if (!consume(":")) {
                    fail("expected ':'");
                }
                json.fields.emplace_back(std::move(key), value(depth + 1));
                skip_space();
            } while (consume(","));
            if (!consume("}")) {
                fail("expected '}'");
            }
        } else if (text[at] == '[') {
            json.type = Json::Type::array;
            ++at;
            skip_space();
            if (consume("]")) {
                return json;
            }
            do {
                json.items.push_back(value(depth + 1));
                skip_space();
            } while (consume(","));
            if (!consume("]")) {
                fail("expected ']'");
            }
        } else if (text[at] == '"') {
            json.type = Json::Type::string;
            json.text = string();
        } else if (consume("true")) {
            json.type = Json::Type::boolean;
            json.boolean = true;
        } else if (consume("false")) {
            json.type = Json::Type::boolean;
        } else if (!consume("null")) {
            json.type = Json::Type::number;
            json.text = number();
            json.number = std::strtod(json.text.c_str(), nullptr);
        }
        return json;
    }

    Json document() {
        Json json = value(0);
        skip_space();
        if (at != text.size()) {
            fail("trailing characters");
        }
        return json;
    }
};

// Python's json escape for `c`, or null when it is written as is.
const char *python_escape(char c) {
    switch (c) {
        case '"':
            return "\\\"";
        case '\\':
            return "\\\\";
        case '\n':
            return "\\n";
        case '\r':
            return "\\r";
        case '\t':
            return "\\t";
        case '\b':
            return "\\b";
        case '\f':
            return "\\f";
        default:
            return nullptr;
    }
}

} // namespace

Json parse_json(std::string_view text) {
    return JsonParser{text}.document();
}

const Json *field(const Json &object, std::string_view key, Json::Type type, const char *type_name) {
    const Json *value = object.find(key);
    if (!value || value->type == Json::Type::null) {
        return nullptr;
    }
    if (value->type != type) {
        throw RequestError(std::string(key) + " must be " + type_name);
    }
    return value;
}

void append_json(std::string &out, std::string_view text) {
    out.push_back('"');
    for (size_t offset = 0; offset < text.size();) {
        const uint32_t c = next_utf8(text, offset);
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(char(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c < 0x20) {
            char escape[8];
            std::snprintf(escape, sizeof(escape), "\\u%04x", c);
            out += escape;
        } else {
            append_utf8(out, c);
        }
    }
    out.push_back('"');
}

std::string python_float(double value) {
    if (std::isnan(value)) {
        return "NaN";
    }
    if (std::isinf(value)) {
        return value < 0 ? "-Infinity" : "Infinity";
    }
    // The shortest round-trip digits, laid out as repr does: positional for exponents -4 to 15.
    char buffer[64];
    const std::to_chars_result result =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    const std::string_view text(buffer, size_t(result.ptr - buffer));
    const size_t e = text.find('e');
    const bool negative = text[0] == '-';
    std::string digits;
    for (char c : text.substr(negative, e - negative)) {
        if (c != '.') {
            digits.push_back(c);
        }
    }
    const int exponent = std::atoi(std::string(text.substr(e + 1)).c_str());
    std::string out = negative ? "-" : "";
    if (exponent < -4 || exponent >= 16) {
        out += digits.substr(0, 1);
        if (digits.size() > 1) {
            out += "." + digits.substr(1);
        }
        char suffix[16];
        std::snprintf(suffix, sizeof(suffix), "e%c%02d", exponent < 0 ? '-' : '+', std::abs(exponent));
        return out + suffix;
    }
    const int point = exponent + 1;
    if (point <= 0) {
        return out + "0." + std::string(size_t(-point), '0') + digits;
    }
    if (size_t(point) >= digits.size()) {
        return out + digits + std::string(size_t(point) - digits.size(), '0') + ".0";
    }
    return out + digits.substr(0, size_t(point)) + "." + digits.substr(size_t(point));
}

void append_python_json_string(std::string &out, std::string_view text) {
    out.push_back('"');
    for (char c : text) {
        const char *escape = python_escape(c);
        if (escape) {
            out += escape;
        } else if (uint8_t(c) < 0x20) {
            char code[8];
            std::snprintf(code, sizeof(code), "\\u%04x", unsigned(c));
            out += code;
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
}

void append_python_json(std::string &out, const Json &value) {
    switch (value.type) {
        case Json::Type::null:
            out += "null";
            return;
        case Json::Type::boolean:
            out += value.boolean ? "true" : "false";
            return;
        case Json::Type::number:
            if (value.text.find_first_of(".eE") != std::string::npos) {
                out += python_float(value.number);
            } else {
                out += value.text == "-0" ? "0" : value.text;
            }
            return;
        case Json::Type::string:
            append_python_json_string(out, value.text);
            return;
        case Json::Type::array:
            out.push_back('[');
            for (size_t i = 0; i < value.items.size(); ++i) {
                out += i ? ", " : "";
                append_python_json(out, value.items[i]);
            }
            out.push_back(']');
            return;
        case Json::Type::object:
            out.push_back('{');
            for (size_t i = 0, written = 0; i < value.fields.size(); ++i) {
                const std::string &key = value.fields[i].first;
                const auto earlier = [&](const auto &field) { return field.first == key; };
                if (std::any_of(value.fields.begin(), value.fields.begin() + std::ptrdiff_t(i), earlier)) {
                    continue;
                }
                out += written++ ? ", " : "";
                append_python_json_string(out, key);
                out += ": ";
                append_python_json(out, *value.find(key));
            }
            out.push_back('}');
            return;
    }
}
