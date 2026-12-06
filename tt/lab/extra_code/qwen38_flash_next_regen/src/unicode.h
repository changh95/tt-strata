// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// Appends `codepoint` as UTF-8, and decodes the codepoint at `offset`, advancing it; invalid bytes decode to U+FFFD.
void append_utf8(std::string &result, uint32_t codepoint);
uint32_t next_utf8(std::string_view text, size_t &offset);

// `text` in NFC with the Unicode 9.0 data of src/unicode_tables.h, as HF tokenizers' NFC normalizer writes it. Throws
// for invalid UTF-8.
std::string nfc(std::string_view text);
