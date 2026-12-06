// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "unicode.h"
#include "unicode_tables.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <vector>

void append_utf8(std::string &result, uint32_t codepoint) {
    if (codepoint <= 0x7f) {
        result.push_back(char(codepoint));
    } else if (codepoint <= 0x7ff) {
        result.push_back(char(0xc0 | (codepoint >> 6)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
        result.push_back(char(0xe0 | (codepoint >> 12)));
        result.push_back(char(0x80 | ((codepoint >> 6) & 0x3f)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    } else {
        result.push_back(char(0xf0 | (codepoint >> 18)));
        result.push_back(char(0x80 | ((codepoint >> 12) & 0x3f)));
        result.push_back(char(0x80 | ((codepoint >> 6) & 0x3f)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    }
}

uint32_t next_utf8(std::string_view text, size_t &offset) {
    const uint8_t first = uint8_t(text[offset++]);
    if (first < 0x80) {
        return first;
    }
    int extra = 0;
    uint32_t result = 0;
    if ((first & 0xe0) == 0xc0) {
        extra = 1;
        result = first & 0x1f;
    } else if ((first & 0xf0) == 0xe0) {
        extra = 2;
        result = first & 0x0f;
    } else if ((first & 0xf8) == 0xf0) {
        extra = 3;
        result = first & 0x07;
    } else {
        return 0xfffd;
    }
    if (offset + size_t(extra) > text.size()) {
        offset = text.size();
        return 0xfffd;
    }
    for (int i = 0; i < extra; ++i) {
        const uint8_t byte = uint8_t(text[offset]);
        if ((byte & 0xc0) != 0x80) {
            return 0xfffd;
        }
        ++offset;
        result = (result << 6) | (byte & 0x3f);
    }
    return result;
}

namespace {

// The range of `ranges`, sorted and disjoint, that holds `codepoint`, or null.
template<class Range, size_t N> const Range *find_range(const Range (&ranges)[N], uint32_t codepoint) {
    const Range *found = std::upper_bound(ranges, ranges + N, codepoint,
                                          [](uint32_t value, const Range &range) { return value < range.first; });
    return found != ranges && codepoint <= found[-1].last ? found - 1 : nullptr;
}

uint8_t combining_class(uint32_t codepoint) {
    const UnicodeCombiningRange *range = find_range(unicode_combining, codepoint);
    return range ? range->value : 0;
}

constexpr uint32_t hangul_first = 0xAC00, hangul_count = 11172, hangul_leadings = 19, hangul_vowels = 21,
                   hangul_trailings = 28;
constexpr uint32_t hangul_leading = 0x1100, hangul_vowel = 0x1161, hangul_trailing = 0x11A7;

[[noreturn]] void reject_utf8(uint32_t codepoint) {
    char hex[16];
    std::snprintf(hex, sizeof(hex), "U+%04X", codepoint);
    throw std::runtime_error(std::string("NFC: invalid UTF-8 at ") + hex);
}

// Appends the full canonical decomposition of `codepoint` to `out`.
void decompose(uint32_t codepoint, std::vector<uint32_t> &out) {
    if (codepoint >= hangul_first && codepoint < hangul_first + hangul_count) {
        const uint32_t index = codepoint - hangul_first;
        out.push_back(hangul_leading + index / (hangul_vowels * hangul_trailings));
        out.push_back(hangul_vowel + index % (hangul_vowels * hangul_trailings) / hangul_trailings);
        if (index % hangul_trailings) {
            out.push_back(hangul_trailing + index % hangul_trailings);
        }
        return;
    }
    const UnicodeDecomposition *end = std::end(unicode_decompositions);
    const UnicodeDecomposition *found =
        std::lower_bound(std::begin(unicode_decompositions), end, codepoint,
                         [](const UnicodeDecomposition &d, uint32_t value) { return d.codepoint < value; });
    if (found == end || found->codepoint != codepoint) {
        out.push_back(codepoint);
        return;
    }
    out.insert(out.end(), unicode_decomposed + found->offset, unicode_decomposed + found->offset + found->count);
}

// The primary composite of `first` and `second`, or 0 when they do not compose.
uint32_t compose(uint32_t first, uint32_t second) {
    if (first >= hangul_leading && first < hangul_leading + hangul_leadings && second >= hangul_vowel &&
        second < hangul_vowel + hangul_vowels) {
        return hangul_first + ((first - hangul_leading) * hangul_vowels + second - hangul_vowel) * hangul_trailings;
    }
    if (first >= hangul_first && first < hangul_first + hangul_count &&
        (first - hangul_first) % hangul_trailings == 0 && second > hangul_trailing &&
        second < hangul_trailing + hangul_trailings) {
        return first + second - hangul_trailing;
    }
    const UnicodeComposition *end = std::end(unicode_compositions);
    const UnicodeComposition *found =
        std::lower_bound(std::begin(unicode_compositions), end, UnicodeComposition{first, second, 0},
                         [](const UnicodeComposition &a, const UnicodeComposition &b) {
                             return a.first < b.first || (a.first == b.first && a.second < b.second);
                         });
    return found != end && found->first == first && found->second == second ? found->composite : 0;
}

} // namespace

std::string nfc(std::string_view text) {
    std::vector<uint32_t> codepoints;
    std::string encoded;
    for (size_t offset = 0; offset < text.size();) {
        const size_t begin = offset;
        const uint32_t codepoint = next_utf8(text, offset);
        encoded.clear();
        append_utf8(encoded, codepoint);
        if (encoded != text.substr(begin, offset - begin)) {
            reject_utf8(codepoint);
        }
        decompose(codepoint, codepoints);
    }
    if (codepoints.empty()) {
        return {};
    }
    std::vector<uint8_t> classes(codepoints.size());
    for (size_t i = 0; i < codepoints.size(); ++i) {
        classes[i] = combining_class(codepoints[i]);
        // Canonical ordering: a stable sort of each run of nonzero combining classes.
        for (size_t j = i; j > 0 && classes[j] != 0 && classes[j - 1] > classes[j]; --j) {
            std::swap(classes[j], classes[j - 1]);
            std::swap(codepoints[j], codepoints[j - 1]);
        }
    }
    // Canonical composition: each codepoint joins the last starter unless a codepoint between them blocks it. A
    // leading nonstarter is no starter.
    size_t starter = 0, kept = 1;
    int last_class = classes[0] == 0 ? 0 : 256;
    for (size_t i = 1; i < codepoints.size(); ++i) {
        const uint32_t composite = compose(codepoints[starter], codepoints[i]);
        if (composite && (last_class < classes[i] || last_class == 0)) {
            codepoints[starter] = composite;
            continue;
        }
        if (classes[i] == 0) {
            starter = kept;
        }
        last_class = classes[i];
        codepoints[kept++] = codepoints[i];
    }
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < kept; ++i) {
        append_utf8(out, codepoints[i]);
    }
    return out;
}
